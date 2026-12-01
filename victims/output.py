"""Sorties : image annotée, photo des nouvelles victimes (avec EXIF date + GPS, lisible par
gestion_donnees/appli/appli_victime.py) et fichier victimes.json.

Couleurs : ROUGE = nouvelle victime (cette image), VERT = victime déjà connue,
GRIS = détection pas encore confirmée.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .registry import Victim
from .tracker import Track

RED, GREEN, GRAY = (0, 0, 255), (0, 200, 0), (160, 160, 160)


def _clock(dt: datetime | None) -> str:
    """Heure locale HH:MM:SS (depuis l'heure UTC du GPS si disponible)."""
    if dt is None:
        return "--:--:--"
    return dt.astimezone().strftime("%H:%M:%S")


def victim_label(v: Victim) -> str:
    if v.lat is None:
        pos = "pos ?"
    else:
        pos = f"{v.lat:.6f},{v.lon:.6f}" + (f" +-{v.sigma:.0f}m" if v.sigma is not None else "")
    return f"#{v.id} {pos} {_clock(v.first_utc)}"


def draw_victims(frame: np.ndarray, visible: list[tuple[Track, Victim | None]],
                 new_ids: set[int], hud: list[str] | None = None) -> np.ndarray:
    out = frame.copy()
    placed: list[tuple[int, int, int, int]] = []   # étiquettes déjà posées (x1, y1, x2, y2)
    for tr, v in visible:
        x1, y1, x2, y2 = (int(round(c)) for c in tr.box)
        if v is None:
            cv2.rectangle(out, (x1, y1), (x2, y2), GRAY, 1)
            continue
        color = RED if v.id in new_ids else GREEN
        pad = 4   # les personnes sont minuscules : cadre élargi pour qu'on les voie
        cv2.rectangle(out, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), color, 2)
        label = victim_label(v) + ("  NOUVELLE" if v.id in new_ids else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        below = y1 - pad - th - 8 <= 0           # pas la place au-dessus : sous la boîte
        ty = y2 + pad + th + 4 if below else y1 - pad - 4
        tx = min(max(0, x1 - pad), max(0, out.shape[1] - tw - 2))
        # Victimes proches : on décale l'étiquette jusqu'à ce qu'elle ne recouvre plus les autres.
        for _ in range(len(placed)):
            rect = (tx, ty - th - 3, tx + tw + 2, ty + 3)
            if not any(r[0] < rect[2] and rect[0] < r[2] and r[1] < rect[3] and rect[1] < r[3]
                       for r in placed):
                break
            ty += (th + 7) if below else -(th + 7)
        placed.append((tx, ty - th - 3, tx + tw + 2, ty + 3))
        cv2.rectangle(out, (tx, ty - th - 3), (tx + tw + 2, ty + 3), color, -1)
        cv2.putText(out, label, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                    1, cv2.LINE_AA)
    if hud:
        y = 20
        for line in hud:
            cv2.putText(out, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
            y += 20
    return out


def _dms(x: float):
    x = abs(x)
    d = int(x)
    m = int((x - d) * 60)
    s = (x - d - m / 60) * 3600
    return (float(d), float(m), round(s, 4))


def _durable_replace(tmp: Path, path: Path) -> None:
    """Remplace `path` par `tmp` après l'avoir forcé sur le disque. Sur le drone, la mission
    se termine souvent par une coupure de batterie : sans fsync, les dernières écritures
    resteraient dans le cache et seraient perdues (fichier vide ou tronqué)."""
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    tmp.replace(path)
    try:   # rend le renommage lui-même durable (Linux ; sans effet ailleurs)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_bytes_durable(path: Path, data: bytes) -> None:
    """Écriture atomique et durable (fichier temporaire + fsync + renommage)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    _durable_replace(tmp, path)


def save_photo(path: Path, image_bgr: np.ndarray, when: datetime | None,
               latlon: tuple[float, float] | None) -> None:
    """JPEG avec EXIF (date/heure + GPS) si Pillow est disponible, sinon JPEG simple.
    Écrit dans un fichier temporaire puis renomme : jamais de photo à moitié écrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        from PIL import ExifTags, Image

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        exif = Image.Exif()
        stamp = (when or datetime.now(timezone.utc)).astimezone().strftime("%Y:%m:%d %H:%M:%S")
        exif[0x0132] = stamp                                  # DateTime
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = stamp       # DateTimeOriginal
        if latlon is not None:
            lat, lon = latlon
            gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
            gps[1], gps[2] = ("N" if lat >= 0 else "S"), _dms(lat)
            gps[3], gps[4] = ("E" if lon >= 0 else "W"), _dms(lon)
        img.save(tmp, "JPEG", quality=92, exif=exif)
    except Exception:
        # Pas de Pillow, ou version trop ancienne pour l'EXIF : la photo passe avant tout.
        ok, buf = cv2.imencode(".jpg", image_bgr)
        if not ok:
            raise RuntimeError("encodage JPEG impossible")
        tmp.write_bytes(buf.tobytes())
    _durable_replace(tmp, path)


def victims_json(victims: list[Victim]) -> dict:
    def iso(dt):
        return dt.astimezone().isoformat(timespec="seconds") if dt else None
    return {
        "Nombre de victimes": len(victims),
        "victimes": [{
            "id": v.id,
            "latitude": v.lat, "longitude": v.lon,
            "incertitude_m": round(v.sigma, 1) if v.sigma is not None else None,
            "premiere_detection": iso(v.first_utc),
            "nb_observations": v.n_obs,
            "photo": v.photo,
        } for v in victims],
    }


def write_victims_json(path: Path, victims: list[Victim]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(victims_json(victims), indent=2, ensure_ascii=False), encoding="utf-8")
    _durable_replace(tmp, path)   # écriture atomique : jamais de fichier à moitié écrit


CSV_HEADER = "heure,id,latitude,longitude,incertitude_m,photo\n"


def append_victims_csv(path: Path, victims: list[Victim]) -> None:
    """Journal en AJOUT SEUL : une ligne par nouvelle victime, jamais réécrit. C'est la
    sortie « GPS out » la plus simple à relire ou à transmettre, et elle survit à tout
    (redémarrage, victimes.json perdu)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(CSV_HEADER)
        for v in victims:
            iso = v.first_utc.astimezone().isoformat(timespec="seconds") if v.first_utc else ""
            lat = f"{v.lat:.7f}" if v.lat is not None else ""
            lon = f"{v.lon:.7f}" if v.lon is not None else ""
            sig = f"{v.sigma:.1f}" if v.sigma is not None else ""
            f.write(f"{iso},{v.id},{lat},{lon},{sig},{v.photo or ''}\n")
        f.flush()
        os.fsync(f.fileno())


def load_victims_json(path: Path) -> list[Victim]:
    """Relit victimes.json (reprise après un redémarrage du programme en cours de mission).
    Les victimes relues n'ont que leur position : pas de vue de référence pour le test
    visuel, donc une personne revue dans leur rayon sera reprise en photo (prudence)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for i, d in enumerate(data["victimes"], start=1):
        if d["id"] != i:
            raise ValueError(f"identifiants non consécutifs dans {path} (attendu {i}, lu {d['id']})")
        utc = datetime.fromisoformat(d["premiere_detection"]) if d.get("premiere_detection") else None
        v = Victim(i, float("-inf"), float("-inf"), utc, [], lat=d.get("latitude"),
                   lon=d.get("longitude"), sigma=d.get("incertitude_m"),
                   n_obs=int(d.get("nb_observations") or 0), photo=d.get("photo"))
        out.append(v)
    return out
