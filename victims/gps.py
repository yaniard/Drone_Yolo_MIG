"""GPS : lecture NMEA 0183 (ATGM336H ou n'importe quel récepteur), en direct ou rejouée.

Toutes les sources exposent `at(t)` : l'état GPS à l'instant t, dans la MÊME horloge que
les images (time.monotonic() en direct, temps de la vidéo en rejeu). La position est
interpolée entre deux fix, ou extrapolée avec la vitesse après le dernier : c'est ce qui
évite le retard de position (jusqu'à v/f, soit 5 m à 5 m/s et 1 Hz).

Format du journal (enregistrement et rejeu) : une ligne par phrase NMEA,
    <t en secondes>,<phrase NMEA complète>
"""

import math
import threading
import time
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

KNOT = 0.514444  # m/s


# --------------------------------------------------------------------------- NMEA

def nmea_checksum(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"


def nmea_sentence(body: str) -> str:
    """'PCAS02,100' -> '$PCAS02,100*1E'."""
    return f"${body}*{nmea_checksum(body)}"


def _fields(line: str) -> list[str] | None:
    """Champs d'une phrase NMEA si la somme de contrôle est bonne, sinon None."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, cs = line[1:].partition("*")
    if nmea_checksum(body) != cs[:2].upper():
        return None
    return body.split(",")


def _coord(value: str, hemi: str, deg_digits: int) -> float | None:
    """'4851.1234','N' -> 48.852057 (ddmm.mmmm -> degrés décimaux)."""
    if not value:
        return None
    x = float(value[:deg_digits]) + float(value[deg_digits:]) / 60.0
    return -x if hemi in ("S", "W") else x


@dataclass
class GpsFix:
    t: float                  # horloge des images (s)
    utc: datetime | None
    lat: float
    lon: float
    alt: float | None         # altitude (m, niveau de la mer)
    speed: float | None       # vitesse sol (m/s)
    course: float | None      # route vraie (degrés, 0 = nord, sens horaire)
    hdop: float | None
    nsat: int | None


class NmeaParser:
    """Assemble les phrases RMC et GGA d'une même époque (même heure UTC) en un GpsFix.

    Accepte tous les préfixes de constellation (GP, GN, BD, GL...)."""

    def __init__(self):
        self._pending: dict[str, dict] = {}
        self._date: str | None = None

    def feed(self, line: str, t: float) -> GpsFix | None:
        f = _fields(line)
        if not f or len(f[0]) < 5:
            return None
        kind, hhmmss = f[0][-3:], f[1] if len(f) > 1 else ""
        if kind == "RMC" and len(f) >= 10:
            if f[2] != "A":          # V = pas de position valide
                return None
            if f[9]:
                self._date = f[9]
            d = self._slot(hhmmss)
            d.update(lat=_coord(f[3], f[4], 2), lon=_coord(f[5], f[6], 3),
                     speed=float(f[7]) * KNOT if f[7] else None,
                     course=float(f[8]) if f[8] else None, rmc=True)
        elif kind == "GGA" and len(f) >= 10:
            if not f[6] or f[6] == "0":  # qualité 0 = pas de fix
                return None
            d = self._slot(hhmmss)
            d.update(lat=_coord(f[2], f[3], 2), lon=_coord(f[4], f[5], 3),
                     nsat=int(f[7]) if f[7] else None,
                     hdop=float(f[8]) if f[8] else None,
                     alt=float(f[9]) if f[9] else None, gga=True)
        else:
            return None
        if not (d.get("rmc") and d.get("gga")) or d["lat"] is None or d["lon"] is None:
            return None
        del self._pending[hhmmss]
        return GpsFix(t=t, utc=self._utc(hhmmss), lat=d["lat"], lon=d["lon"], alt=d.get("alt"),
                      speed=d.get("speed"), course=d.get("course"), hdop=d.get("hdop"),
                      nsat=d.get("nsat"))

    def _slot(self, key: str) -> dict:
        if key not in self._pending:
            while len(self._pending) >= 4:  # époques incomplètes : on oublie les plus vieilles
                self._pending.pop(next(iter(self._pending)))
            self._pending[key] = {}
        return self._pending[key]

    def _utc(self, hhmmss: str) -> datetime | None:
        if not self._date or len(hhmmss) < 6:
            return None
        try:
            d = datetime.strptime(self._date + hhmmss[:6], "%d%m%y%H%M%S")
        except ValueError:
            return None
        frac = float(hhmmss[6:]) if len(hhmmss) > 6 and hhmmss[6] == "." else 0.0
        return d.replace(tzinfo=timezone.utc) + timedelta(seconds=frac)


# --------------------------------------------------------------------------- état GPS

@dataclass
class GpsState:
    """État GPS à un instant t (interpolé ou extrapolé)."""
    t: float
    lat: float
    lon: float
    alt: float | None
    vel_e: float              # vitesse est (m/s)
    vel_n: float              # vitesse nord (m/s)
    speed: float | None
    course: float | None
    hdop: float | None
    nsat: int | None
    utc: datetime | None
    age: float                # temps depuis le dernier fix réellement reçu (s)


def _velocity(fix: GpsFix) -> tuple[float, float]:
    if fix.speed is None or fix.course is None:
        return 0.0, 0.0
    c = math.radians(fix.course)
    return fix.speed * math.sin(c), fix.speed * math.cos(c)


class GpsTrack:
    """Historique des fix + interpolation. Base commune des sources GPS."""

    def __init__(self, max_age_s: float = 2.0, maxlen: int = 36000):
        self.max_age_s = max_age_s
        self._fixes: deque[GpsFix] = deque(maxlen=maxlen)
        self._times: deque[float] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.first_fix: GpsFix | None = None

    def add(self, fix: GpsFix) -> None:
        with self._lock:
            if self._times and fix.t < self._times[-1]:
                return  # hors d'ordre : ignoré
            self._fixes.append(fix)
            self._times.append(fix.t)
            if self.first_fix is None:
                self.first_fix = fix

    def latest(self) -> GpsFix | None:
        with self._lock:
            return self._fixes[-1] if self._fixes else None

    def at(self, t: float) -> GpsState | None:
        with self._lock:
            if not self._fixes:
                return None
            i = bisect_right(self._times, t)   # self._fixes[i-1].t <= t < self._fixes[i].t
            if i == 0:
                return None                    # avant le premier fix
            f0 = self._fixes[i - 1]
            f1 = self._fixes[i] if i < len(self._fixes) else None
        if f1 is not None and f1.t > f0.t and f1.t - f0.t <= self.max_age_s:
            a = (t - f0.t) / (f1.t - f0.t)
            lerp = lambda x0, x1: x0 if x0 is None or x1 is None else x0 + a * (x1 - x0)  # noqa: E731
            v0, v1 = _velocity(f0), _velocity(f1)
            utc = f0.utc + (f1.utc - f0.utc) * a if f0.utc and f1.utc else f0.utc
            return GpsState(t, lerp(f0.lat, f1.lat), lerp(f0.lon, f1.lon), lerp(f0.alt, f1.alt),
                            lerp(v0[0], v1[0]), lerp(v0[1], v1[1]), f1.speed, f1.course,
                            f1.hdop, f1.nsat, utc, 0.0)
        age = t - f0.t
        if age > self.max_age_s:
            return None                        # GPS perdu
        ve, vn = _velocity(f0)
        dn, de = vn * age, ve * age            # extrapolation à vitesse constante
        lat = f0.lat + math.degrees(dn / 6378137.0)
        lon = f0.lon + math.degrees(de / (6378137.0 * math.cos(math.radians(f0.lat))))
        utc = f0.utc + timedelta(seconds=age) if f0.utc else None
        return GpsState(t, lat, lon, f0.alt, ve, vn, f0.speed, f0.course, f0.hdop, f0.nsat,
                        utc, age)


# --------------------------------------------------------------------------- sources

class NullGps(GpsTrack):
    """Pas de GPS : at() renvoie toujours None (seule la vision peut alors relier)."""

    def at(self, t: float) -> None:
        return None

    def close(self) -> None:
        pass


class ReplayGps(GpsTrack):
    """Rejoue un journal NMEA horodaté (<t>,<phrase>) : même horloge que la vidéo."""

    def __init__(self, log_path: str, max_age_s: float = 2.0, latency_s: float = 0.0):
        super().__init__(max_age_s)
        parser = NmeaParser()
        for line in Path(log_path).read_text(encoding="ascii", errors="replace").splitlines():
            t_str, sep, sentence = line.partition(",")
            if not sep:
                continue
            try:
                t = float(t_str) - latency_s
            except ValueError:
                continue
            try:
                fix = parser.feed(sentence, t)
            except (ValueError, IndexError):
                continue
            if fix:
                self.add(fix)

    def close(self) -> None:
        pass


class SerialGps(GpsTrack):
    """GPS série (UART du Pi, ex. /dev/ttyAMA0 ou /dev/serial0) lu dans un thread.

    t = time.monotonic() à la réception, moins latency_s. log_path : enregistre toutes les
    phrases horodatées pour rejouer le vol plus tard (ReplayGps).

    Ne plante jamais : le port est ouvert DANS le thread, et rouvert tant qu'il le faut.
      - port absent au démarrage ou débranché en vol -> nouvel essai toutes les 2 s ;
      - plus aucune phrase NMEA valide pendant `silence_s` (GPS redémarré après une
        coupure : il repart à 9600 bauds) -> reconnexion. Avec configure=True,
        l'ATGM336H est reconfiguré (115200 bauds, rate_hz) à chaque (re)connexion ;
        sinon on essaie tour à tour baud, 9600 et 115200.
    `status` décrit l'état courant (pour le journal).
    """

    def __init__(self, port: str, baud: int = 9600, max_age_s: float = 2.0,
                 latency_s: float = 0.0, log_path: str | None = None,
                 clock=time.monotonic, configure: bool = False, rate_hz: int = 10,
                 silence_s: float = 3.0):
        super().__init__(max_age_s)
        self.port = port
        self._bauds = [baud] + [b for b in (9600, 115200) if b != baud]
        self._baud_i = 0
        self._configure = configure
        self._rate_hz = rate_hz
        self._silence_s = silence_s
        self._latency = latency_s
        self._clock = clock
        self._serial = None
        self._log = None
        if log_path:
            try:
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                # errors="replace" : le bruit reçu à un mauvais débit contient des caractères
                # non ASCII ; sans ça, l'écriture lèverait une exception.
                self._log = open(log_path, "a", encoding="ascii", errors="replace", buffering=1)
            except OSError:
                self._log = None   # pas de journal NMEA plutôt que pas de GPS
        self._parser = NmeaParser()
        self._running = True
        self.lines = 0
        self.reconnects = 0
        self.status = "démarrage"
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gps")
        self._thread.start()

    def _open(self) -> None:
        import serial  # pyserial (requirements-pi.txt)

        if self._configure:
            configure_atgm336h(self.port, baud_now=9600, baud_new=115200, rate_hz=self._rate_hz)
            baud = 115200
        else:
            baud = self._bauds[self._baud_i % len(self._bauds)]
        self._serial = serial.Serial(self.port, baud, timeout=0.5)
        self.status = f"ouvert {self.port} {baud} bauds"

    def _close_port(self) -> None:
        s, self._serial = self._serial, None
        if s is not None:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def _loop(self) -> None:
        self._last_valid = self._clock()
        while self._running:
            try:
                self._step()
            except Exception as e:  # noqa: BLE001  le thread GPS ne doit JAMAIS mourir
                self.status = f"erreur interne ({e.__class__.__name__}: {e}) : reconnexion"
                self._close_port()
                time.sleep(1.0)

    def _step(self) -> None:
        """Une lecture (ou une tentative d'ouverture). Toute exception imprévue remonte à
        _loop, qui ferme le port et recommence."""
        if self._serial is None:
            try:
                self._open()
                self._last_valid = self._clock()
            except Exception as e:  # noqa: BLE001  (port absent, droits, débit refusé...)
                self.status = f"absent ({e.__class__.__name__}: {e})"
                self._close_port()
                time.sleep(2.0)
            return
        try:
            raw = self._serial.readline()
        except Exception as e:  # noqa: BLE001  (câble débranché, UART en erreur)
            self.status = f"erreur de lecture ({e.__class__.__name__}) : reconnexion"
            self._close_port()
            self.reconnects += 1
            time.sleep(1.0)
            return
        t = self._clock()
        if raw:
            line = raw.decode("ascii", errors="replace").strip()
            self.lines += 1
            if _fields(line) is not None:
                self._last_valid = t
            if self._log:
                try:
                    self._log.write(f"{t:.4f},{line}\n")
                except (OSError, ValueError):   # SD pleine : on arrête d'enregistrer, pas de lire
                    self._log = None
            try:
                fix = self._parser.feed(line, t - self._latency)
            except (ValueError, IndexError):   # phrase corrompue mais somme de contrôle OK
                fix = None
            if fix:
                self.add(fix)
        if t - self._last_valid > self._silence_s:
            self.status = f"muet depuis {self._silence_s:.0f} s : reconnexion"
            self._close_port()
            self._baud_i += 1
            self.reconnects += 1

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self._close_port()
        if self._log:
            self._log.close()


def configure_atgm336h(port: str, baud_now: int = 9600, baud_new: int = 115200,
                       rate_hz: int = 10) -> None:
    """Passe un ATGM336H (puce AT6558, protocole CASIC) en `baud_new` bauds et `rate_hz` Hz.

    À 9600 bauds avec toutes les phrases activées, même 1 Hz est presque saturé : il faut
    monter le débit AVANT la fréquence. Réglage non sauvegardé en flash : à refaire à chaque
    démarrage (sans danger s'il est déjà appliqué).
    Commandes : $PCAS01 (débit : 0=4800 1=9600 2=19200 3=38400 4=57600 5=115200),
                $PCAS02 (intervalle entre fix en ms : 1000, 500, 200, 100).
    """
    import serial

    codes = {4800: 0, 9600: 1, 19200: 2, 38400: 3, 57600: 4, 115200: 5}
    if baud_new not in codes:
        raise ValueError(f"débit non supporté : {baud_new}")
    if baud_now != baud_new:
        with serial.Serial(port, baud_now, timeout=1) as s:
            s.write((nmea_sentence(f"PCAS01,{codes[baud_new]}") + "\r\n").encode("ascii"))
            s.flush()
        time.sleep(0.3)
    with serial.Serial(port, baud_new, timeout=1) as s:
        s.write((nmea_sentence(f"PCAS02,{int(round(1000 / rate_hz))}") + "\r\n").encode("ascii"))
        s.flush()
    time.sleep(0.3)
