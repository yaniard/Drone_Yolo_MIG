"""photosend : photo + mail quand une NOUVELLE victime apparaît.

Branché dans detect.py, video_demo_v2.py, mac_demo_v2.py et drone_victimes.py :

    add_victim_args(parser)                       # options --victims, --gps, --no-mail...
    recorder = VictimRecorder.from_args(args)     # None si --victims absent
    ...
    res = recorder.process(frame, personnes)      # personnes = filter.filter(dets)
    image = recorder.annotate(frame, res)         # nouvelles en rouge, connues en vert

À chaque image, VictimRecorder demande au module victimes si chaque personne est nouvelle
ou déjà vue. Pour une NOUVELLE victime :
  1. PHOTO : sous-dossier --photo-dir/victime_<id>_<date>/ (format de appli_victime.py)
     avec la photo annotée (EXIF date + GPS) et victimes.json de la détection
     ({"Nombre de victimes", "Localisation": [lat, lon], "Heure", "Etat"}) ; la liste
     complète --photo-dir/victimes.json est mise à jour, une ligne ajoutée à victimes.csv ;
  2. MAIL (classe Mailer) : la même photo + le même victimes.json (au sol, mail.py les
     range dans un sous-dossier que l'appli lit tel quel), positions et lien Google Maps
     dans le texte, envoyé en tâche de fond. Sans réseau, le mail attend et repart toutes les 30 s ; l'envoi ne
     bloque ni ne fait planter la détection.

Identifiants mail dans gestion_donnees/mail/mail_config.json (ignoré par git) :
    {"user": "xxx@gmail.com", "password": "mot de passe d'application", "to": "xxx@gmail.com"}
ou variables d'environnement MAIL_USER, MAIL_PASSWORD, MAIL_TO.

Robustesse : une erreur dans le module victimes (calcul, carte SD pleine...) est
journalisée et l'image est sautée ; la détection continue. Le GPS ne bloque jamais le
démarrage (port ouvert et rouvert dans son propre thread).
"""

import argparse
import json
import os
import queue
import smtplib
import threading
import time
import traceback
from email.message import EmailMessage
from pathlib import Path

import numpy as np

from .config import Config
from .gps import NullGps, SerialGps
from .output import (append_victims_csv, draw_victims, load_victims_json, save_photo,
                     write_bytes_durable, write_victims_json)
from .pipeline import FrameResult, VictimPipeline

DEFAULT_PHOTO_DIR = "gestion_donnees/appli/image_victime"
DEFAULT_MAIL_CONFIG = "gestion_donnees/mail/mail_config.json"

# --------------------------------------------------------------------------- mail

class Mailer:
    def __init__(self, user: str, password: str, to: str | None = None,
                 host: str = "smtp.gmail.com", port: int = 465, retry_s: float = 30.0,
                 log=print):
        self.user, self.password, self.to = user, password, to or user
        self.host, self.port, self.retry_s = host, port, retry_s
        self.log = log
        self.sent = 0
        self._q: queue.Queue[EmailMessage] = queue.Queue()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mail")
        self._thread.start()

    @classmethod
    def from_config(cls, path: str | None, log=print) -> "Mailer | None":
        cfg = {}
        if path and Path(path).exists():
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        user = cfg.get("user") or os.environ.get("MAIL_USER")
        password = cfg.get("password") or os.environ.get("MAIL_PASSWORD")
        if not user or not password:
            return None
        return cls(user, password, cfg.get("to") or os.environ.get("MAIL_TO"),
                   cfg.get("host", "smtp.gmail.com"), int(cfg.get("port", 465)), log=log)

    @property
    def pending(self) -> int:
        return self._q.qsize()

    def send_victims(self, photo: Path, new, victims, detection_json: bytes) -> None:
        """Prépare le mail tout de suite (photo lue maintenant) et le met en file.
        detection_json : le JSON de la détection (format de appli_victime.py, voir
        detection_json()), joint sous le nom victimes.json."""
        when = new[0].first_utc
        stamp = when.astimezone() if when else None
        m = EmailMessage()
        ids = ", ".join(f"#{v.id}" for v in new)
        m["Subject"] = (f"{len(new)} nouvelle(s) victime(s) {ids} - total {len(victims)} - "
                        + (f"{stamp:%d/%m/%Y %H:%M:%S}" if stamp else time.strftime("%d/%m/%Y %H:%M:%S")))
        m["From"], m["To"] = self.user, self.to
        lines = [f"Nombre de victimes : {len(victims)} (nouvelle(s) : {ids})",
                 "Etat : Non secouru", "Localisation :"]
        for v in new:
            if v.lat is not None:
                sig = f" (± {v.sigma:.0f} m)" if v.sigma is not None else ""
                lines.append(f"  #{v.id} : {v.lat:.7f}, {v.lon:.7f}{sig}  "
                             f"https://maps.google.com/?q={v.lat:.7f},{v.lon:.7f}")
            else:
                lines.append(f"  #{v.id} : position inconnue (pas de GPS)")
        m.set_content("\n".join(lines))
        m.add_attachment(photo.read_bytes(), maintype="image", subtype="jpeg",
                         filename=photo.name)
        m.add_attachment(detection_json, maintype="application", subtype="json",
                         filename="victimes.json")
        self._q.put(m)

    def _loop(self) -> None:
        msg = None
        while self._running:
            if msg is None:
                try:
                    msg = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
            try:
                with smtplib.SMTP_SSL(self.host, self.port, timeout=20) as s:
                    s.login(self.user, self.password)
                    s.send_message(msg)
                self.sent += 1
                self.log(f"  MAIL envoyé : {msg['Subject']}")
                msg = None
            except Exception as e:  # noqa: BLE001  pas de réseau, refus du serveur...
                self.log(f"  MAIL pas envoyé ({e.__class__.__name__}: {e}) : nouvel essai dans "
                         f"{self.retry_s:.0f} s ({self._q.qsize() + 1} en attente)")
                t_end = time.monotonic() + self.retry_s
                while self._running and time.monotonic() < t_end:
                    time.sleep(0.5)

    def close(self, wait_s: float = 10.0) -> None:
        """Laisse jusqu'à wait_s secondes pour vider la file, puis arrête."""
        t_end = time.monotonic() + wait_s
        while not self._q.empty() and time.monotonic() < t_end:
            time.sleep(0.2)
        self._running = False
        self._thread.join(timeout=2.0)


# --------------------------------------------------------------------------- photo

def detection_json(new, when) -> bytes:
    """JSON d'UNE détection (une photo), au format lu par gestion_donnees/appli/appli_victime.py :
        {"Nombre de victimes": 2, "Localisation": [48.8566, 2.3522],
         "Heure": "2026-12-01-15-28-13", "Etat": "en_attente"}
    Nombre de victimes = victimes nouvelles sur cette photo (l'appli s'en sert pour
    l'urgence) ; Localisation = position de la première, ou null sans GPS (l'appli prend
    alors le GPS de l'EXIF) ; Heure = heure locale de la détection ; l'appli passe Etat à
    "secouru" quand on clique sur « Victimes secourues »."""
    located = [v for v in new if v.lat is not None]
    stamp = when.astimezone() if when else None
    data = {
        "Nombre de victimes": len(new),
        "Localisation": [round(located[0].lat, 7), round(located[0].lon, 7)] if located else None,
        "Heure": f"{stamp:%Y-%m-%d-%H-%M-%S}" if stamp else time.strftime("%Y-%m-%d-%H-%M-%S"),
        "Etat": "en_attente",
    }
    return json.dumps(data, indent=4, ensure_ascii=False).encode("utf-8")


def add_victim_args(p: argparse.ArgumentParser, always_on: bool = False) -> None:
    g = p.add_argument_group("victimes (photo seulement pour une NOUVELLE victime)")
    if not always_on:
        g.add_argument("--victims", action="store_true",
                       help="active l'identification des victimes et la prise de photo")
    g.add_argument("--gps", default="none",
                   help="port série du GPS (ex. /dev/serial0) ou none (test visuel seul)")
    g.add_argument("--gps-baud", type=int, default=9600, help="débit du GPS (défaut : 9600)")
    g.add_argument("--gps-configure", action="store_true",
                   help="ATGM336H : passe en 115200 bauds et 10 Hz à chaque (re)connexion")
    g.add_argument("--gps-log", default=None, help="enregistre les phrases NMEA horodatées")
    g.add_argument("--photo-dir", default=DEFAULT_PHOTO_DIR,
                   help=f"dossier des photos, victimes.json et victimes.csv "
                        f"(défaut : {DEFAULT_PHOTO_DIR})")
    g.add_argument("--victims-config", default=None,
                   help="JSON de réglages (champs de victims/config.py)")
    g.add_argument("--hfov", type=float, default=None, help="champ horizontal de la caméra (°)")
    g.add_argument("--agl", type=float, default=None,
                   help="hauteur de vol au-dessus du sol (m) ; sinon altitude GPS")
    g.add_argument("--mail-config", default=DEFAULT_MAIL_CONFIG,
                   help=f"identifiants mail : un mail par photo (défaut : {DEFAULT_MAIL_CONFIG})")
    g.add_argument("--no-mail", action="store_true", help="pas d'envoi de mail")


class VictimRecorder:
    def __init__(self, cfg: Config, gps, photo_dir: str, verbose: bool = True):
        self.cfg = cfg
        self.gps = gps
        self.photo_dir = Path(photo_dir)
        self.verbose = verbose
        self.log = print                          # remplaçable (ex. logging.info)
        self.pipe: VictimPipeline | None = None   # créé à la 1re image (taille connue)
        self.errors = 0                           # images ou photos sautées sur erreur
        self._restored = []
        self._saved_sig = None                    # état de victimes.json au dernier save()
        self.mailer: Mailer | None = None         # un mail par photo (photo + victimes.json)

    @classmethod
    def from_args(cls, args, force: bool = False) -> "VictimRecorder | None":
        if not force and not getattr(args, "victims", False):
            return None
        cfg = Config.load(args.victims_config, hfov_deg=args.hfov, agl_m=args.agl)
        if args.gps == "none":
            gps = NullGps()
        else:
            # Ouverture (et configuration de l'ATGM336H) dans le thread du GPS : un port
            # absent ne bloque pas le démarrage, il est réessayé toutes les 2 s.
            gps = SerialGps(args.gps, args.gps_baud, cfg.gps_max_age_s, log_path=args.gps_log,
                            configure=args.gps_configure, rate_hz=10)
        rec = cls(cfg, gps, args.photo_dir)
        if not getattr(args, "no_mail", False):
            rec.mailer = Mailer.from_config(getattr(args, "mail_config", None),
                                            log=lambda s: rec.log(s))
        mail = f"mail vers {rec.mailer.to}" if rec.mailer else "pas de mail"
        print(f"Victimes : GPS {args.gps} | photos dans {args.photo_dir} | {mail} | "
              f"alpha {cfg.alpha} | test visuel {cfg.match_method}")
        return rec

    @property
    def victims(self):
        return self.pipe.victims if self.pipe else list(self._restored)

    def resume(self, boot_time: float | None) -> str:
        """À appeler avant la première image. Si victimes.json a été écrit depuis le dernier
        démarrage du Pi (boot_time, secondes epoch), c'est la MÊME mission : le programme a
        redémarré (plantage, watchdog) -> on reprend ses victimes et leur numérotation.
        Sinon c'est le fichier d'une mission précédente : renommé, jamais effacé.
        boot_time None -> toujours reprendre."""
        path = self.photo_dir / "victimes.json"
        if not path.exists():
            return "nouvelle mission"
        mtime = path.stat().st_mtime
        if boot_time is not None and mtime < boot_time:
            old = path.with_name(time.strftime("victimes_%Y%m%d_%H%M%S.json",
                                               time.localtime(mtime)))
            path.replace(old)
            return f"nouvelle mission (fichier précédent renommé {old.name})"
        try:
            self._restored = load_victims_json(path)
        except Exception as e:  # noqa: BLE001  fichier illisible : mis de côté
            bad = path.with_name(time.strftime("victimes_illisible_%Y%m%d_%H%M%S.json"))
            path.replace(bad)
            return f"nouvelle mission (victimes.json illisible : {e} ; renommé {bad.name})"
        return f"reprise de la mission : {len(self._restored)} victime(s) déjà enregistrée(s)"

    def process(self, frame: np.ndarray, people, t: float | None = None) -> FrameResult:
        """people : détections de personnes (yolo_pi.processing.Detection). t : horloge
        commune avec le GPS (time.monotonic() par défaut ; pour une vidéo, son temps).
        Ne lève jamais d'exception : en cas d'erreur, l'image est sautée et journalisée."""
        t = time.monotonic() if t is None else t
        try:
            if self.pipe is None:
                self.pipe = VictimPipeline(self.cfg, self.gps, (frame.shape[1], frame.shape[0]))
                if self._restored:
                    self.pipe.restore(self._restored)
            res = self.pipe.process(frame, t, people)
        except Exception:  # noqa: BLE001
            self.errors += 1
            self.log(f"ERREUR module victimes (image sautée, {self.errors} au total) :\n"
                     f"{traceback.format_exc()}")
            return FrameResult(t, None, [])
        for d in res.decisions:
            if self.verbose:
                self.log(f"  -> victime #{d.victim.id} {d.reason}")
        if res.new_victims:
            try:
                self._photo(frame, res)
            except Exception:  # noqa: BLE001  (carte SD pleine, droits...) : on continue
                self.errors += 1
                self.log(f"ERREUR enregistrement photo / victimes.json :\n"
                         f"{traceback.format_exc()}")
        return res

    def save(self) -> None:
        """Réécrit victimes.json si une position a été affinée depuis la dernière écriture
        (la position d'une victime s'améliore tant qu'elle reste dans l'image). À appeler
        régulièrement (drone_victimes.py : à chaque ligne d'état) et à l'arrêt."""
        sig = tuple((v.id, v.n_obs, v.lat, v.lon, v.photo) for v in self.victims)
        if sig == self._saved_sig or not self.victims:
            return
        try:
            write_victims_json(self.photo_dir / "victimes.json", self.victims)
            self._saved_sig = sig
        except Exception:  # noqa: BLE001
            self.errors += 1
            self.log(f"ERREUR écriture victimes.json :\n{traceback.format_exc()}")

    def annotate(self, frame: np.ndarray, res: FrameResult, hud: list[str] | None = None):
        return draw_victims(frame, res.visible, {v.id for v in res.new_victims}, hud)

    def status(self, res: FrameResult) -> str:
        gps = "GPS ok" if res.gps is not None else "GPS -"
        new = f" (+{len(res.new_victims)})" if res.new_victims else ""
        return f"victimes {len(self.victims)}{new} | {gps}"

    def _photo(self, frame: np.ndarray, res: FrameResult) -> None:
        new = res.new_victims
        when = new[0].first_utc
        stamp = when.astimezone().strftime("%Y%m%d_%H%M%S") if when else time.strftime("%Y%m%d_%H%M%S")
        ids = "-".join(f"{v.id:03d}" for v in new)
        name = f"victime_{ids}_{stamp}"
        # Un sous-dossier par détection (photo + JSON) : c'est ce que lit appli_victime.py,
        # et c'est ce que mail.py recrée au sol à partir du mail.
        folder = self.photo_dir / name
        path = folder / f"{name}.jpg"
        det_json = detection_json(new, when)
        first = new[0]
        if first.lat is not None:
            latlon = (first.lat, first.lon)
        elif res.gps is not None:
            latlon = (res.gps.lat, res.gps.lon)   # pas de position de la victime : celle du drone
        else:
            latlon = None
        try:
            save_photo(path, self.annotate(frame, res), when, latlon)
            write_bytes_durable(folder / "victimes.json", det_json)
            for v in new:
                v.photo = f"{name}/{path.name}"
        finally:   # même si la photo échoue, les positions doivent être enregistrées
            write_victims_json(self.photo_dir / "victimes.json", self.victims)
            append_victims_csv(self.photo_dir / "victimes.csv", new)
        if self.verbose:
            self.log(f"  PHOTO {path}")
        if self.mailer:
            try:   # le mail ne doit jamais gêner la détection
                self.mailer.send_victims(path, new, self.victims, det_json)
            except Exception:  # noqa: BLE001
                self.log(f"ERREUR préparation du mail :\n{traceback.format_exc()}")

    def close(self) -> None:
        self.save()
        self.gps.close()
        if self.mailer:
            self.mailer.close()
