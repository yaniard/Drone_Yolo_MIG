"""Détecteur qui ne s'arrête jamais : accélérateur Hailo d'abord, CPU en secours.

  - Hailo absent au démarrage (pas branché, pilote, HEF manquant ou incompatible)
    -> modèle ONNX sur le CPU (plus lent, mêmes détections), et nouvel essai du Hailo
    toutes les `retry_s` secondes.
  - Erreur du Hailo en vol (timeout, appareil réinitialisé) -> l'image est refaite sur le
    CPU tout de suite, le Hailo est libéré puis réessayé plus tard.
  - Le CPU échoue aussi -> image sans détection ; après `max_failures` échecs d'affilée,
    exception : le programme s'arrête et systemd le relance (drone-victimes.service).
"""

import math
import time
import traceback

from .detector import Detector, Timings


class ResilientDetector:
    def __init__(self, primary: str, fallback: str | None, conf: float, iou: float,
                 resize: str, threads: int | None = None, retry_s: float = 30.0,
                 max_failures: int = 30, log=print):
        self.primary_path, self.fallback_path = primary, fallback
        self._kw = dict(conf=conf, iou=iou, threads=threads, resize=resize)
        self.retry_s = retry_s
        self.max_failures = max_failures
        self.log = log
        self.failures = 0          # échecs d'affilée (aucun moteur n'a répondu)
        self.switches = 0          # nombre de basculements vers le CPU
        self.primary = self._load(primary, "principal")
        # Le secours est chargé dès le départ : s'il est cassé (fichier absent, onnxruntime
        # manquant), on le sait au sol, pas au moment où le Hailo tombe en vol.
        self.fallback = self._load(fallback, "secours") if fallback else None
        if self.primary is None and self.fallback is None:
            raise RuntimeError("Aucun moteur d'inférence utilisable (voir les erreurs ci-dessus)")
        if self.primary and self.fallback and self.primary.names != self.fallback.names:
            self.log(f"ATTENTION classes différentes : principal {self.primary.names} / "
                     f"secours {self.fallback.names}")
        self._next_retry = math.inf if self.primary else time.monotonic() + retry_s

    def _load(self, path: str, role: str) -> Detector | None:
        try:
            det = Detector(path, **self._kw)
            self.log(f"Moteur {role} : {path} ({det.backend.name}, {det.family}, "
                     f"entrée {det.imgsz}, classes {det.names})")
            return det
        except Exception as e:  # noqa: BLE001
            self.log(f"Moteur {role} indisponible : {path} -> {e.__class__.__name__}: {e}")
            return None

    @property
    def active(self) -> Detector | None:
        return self.primary or self.fallback

    @property
    def active_name(self) -> str:
        d = self.active
        return d.backend.name if d else "aucun"

    @property
    def names(self) -> list[str]:
        return self.active.names if self.active else []

    def _drop_primary(self) -> None:
        det, self.primary = self.primary, None
        try:
            det.close()
        except Exception:  # noqa: BLE001
            pass
        self.switches += 1
        self._next_retry = time.monotonic() + self.retry_s

    def __call__(self, frame):
        """Renvoie (détections, chronos, nom du moteur utilisé ou None)."""
        if self.primary is None and time.monotonic() >= self._next_retry:
            self.primary = self._load(self.primary_path, "principal (nouvel essai)")
            self._next_retry = math.inf if self.primary else time.monotonic() + self.retry_s
        for det in (self.primary, self.fallback):
            if det is None:
                continue
            try:
                dets, t = det(frame)
            except Exception:  # noqa: BLE001
                role = "principal" if det is self.primary else "secours"
                self.log(f"ERREUR moteur {role} ({det.backend.name}) :\n{traceback.format_exc()}")
                if det is self.primary:
                    self._drop_primary()
                    self.log(f"-> bascule sur le CPU ; nouvel essai du principal dans "
                             f"{self.retry_s:.0f} s")
                continue
            self.failures = 0
            return dets, t, det.backend.name
        self.failures += 1
        if self.failures >= self.max_failures:
            raise RuntimeError(f"{self.failures} images d'affilée sans aucun moteur d'inférence")
        return [], Timings(), None

    def close(self) -> None:
        for det in (self.primary, self.fallback):
            if det is not None:
                try:
                    det.close()
                except Exception:  # noqa: BLE001
                    pass
