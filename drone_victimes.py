#!/usr/bin/env python3
"""Programme embarqué du drone : GPS in -> GPS out.

    caméra ──> YOLO HERIDAL (Hailo-8, ou CPU en secours) ──> personnes ──┐
    GPS ATGM336H (UART) ─────────────────────────────────────────────────┤
                                                                          v
                         suivi image à image + test GPS + test visuel (module victimes/)
                                                                          │
                     NOUVELLE victime ────────────────────────────────────┘
                       -> photo annotée (EXIF date + position GPS de la victime)
                       -> victimes.json (liste complète, relue par mail / appli)
                       -> victimes.csv  (une ligne par victime, ajout seul)

Lancement sur le Pi (ou automatiquement au démarrage : deploy/drone-victimes.service) :

    python drone_victimes.py --gps /dev/serial0 --gps-configure --agl 30

Sans HEF compilé (ou sans Hailo), il tourne sur le CPU avec le .onnx : rien à changer.
Test sur PC avec une vidéo et sans GPS :

    python drone_victimes.py --camera video_test.mp4 --gps none --max-frames 300

Ce qui ne doit PAS arrêter le programme, et ce qu'il fait à la place :
    Hailo absent / en panne       -> CPU (ONNX), nouvel essai du Hailo toutes les 30 s
    caméra figée ou débranchée    -> rouverte (essai toutes les 2 s)
    GPS absent / muet / débranché -> rouvert (et reconfiguré) en tâche de fond ; en
                                     attendant, test visuel seul
    erreur dans le module victimes-> image sautée, journalisée
    carte SD pleine               -> photo perdue mais journalisée, la détection continue
    blocage complet (pilote...)   -> le watchdog systemd tue et relance le programme, qui
                                     reprend victimes.json de la mission en cours
"""

import argparse
import logging
import logging.handlers
import os
import shutil
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

import filter as person_filter
from victims.photosend import VictimRecorder, add_victim_args
from yolo_pi.camera import Camera
from yolo_pi.resilient import ResilientDetector

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("drone")


def here(p: str) -> str:
    """Chemin relatif -> relatif au dossier du programme (indépendant du dossier courant,
    indispensable quand systemd le lance)."""
    return p if p in ("none", "auto") or Path(p).is_absolute() else str(ROOT / p)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Drone : détection de victimes, GPS in -> GPS out")
    g = p.add_argument_group("modèle")
    g.add_argument("--model", default="models/heridal_v1_640.hef",
                   help="moteur principal : .hef (Hailo-8), .onnx ou dossier NCNN "
                        "(défaut : models/heridal_v1_640.hef)")
    g.add_argument("--fallback-model", default="models/heridal_v1_640.onnx",
                   help="moteur de secours sur CPU, ou none (défaut : models/heridal_v1_640.onnx)")
    g.add_argument("--resize", choices=["letterbox", "stretch"], default="stretch",
                   help="stretch pour HERIDAL (dataset étiré par Roboflow) (défaut : stretch)")
    g.add_argument("--conf", type=float, default=0.25, help="seuil de confiance (défaut : 0.25)")
    g.add_argument("--iou", type=float, default=0.45, help="seuil IoU de la NMS (défaut : 0.45)")
    g.add_argument("--threads", type=int, default=None, help="threads CPU du secours (défaut : 4)")
    g.add_argument("--retry-s", type=float, default=30.0,
                   help="délai avant de réessayer le Hailo après une panne (défaut : 30 s)")
    g = p.add_argument_group("caméra")
    g.add_argument("--camera", default="auto",
                   help="auto, csi, index OpenCV, /dev/videoN ou fichier vidéo (défaut : auto)")
    g.add_argument("--cam-width", type=int, default=640)
    g.add_argument("--cam-height", type=int, default=480)
    g.add_argument("--cam-fps", type=int, default=30)
    g.add_argument("--camera-timeout", type=float, default=3.0,
                   help="caméra rouverte si aucune image pendant ce temps (défaut : 3 s)")
    add_victim_args(p, always_on=True)
    g = p.add_argument_group("journal et tests")
    g.add_argument("--log-dir", default="logs", help="journaux du programme et du GPS (défaut : logs)")
    g.add_argument("--status-every", type=float, default=2.0,
                   help="une ligne d'état toutes les N secondes (défaut : 2)")
    g.add_argument("--min-free-mb", type=float, default=300.0,
                   help="alerte si moins d'espace libre sur la carte SD (défaut : 300 Mo)")
    g.add_argument("--max-frames", type=int, default=0, help="s'arrête après N images (tests)")
    g.add_argument("--no-resume", action="store_true",
                   help="ne reprend jamais victimes.json (sinon : reprise si même démarrage du Pi)")
    # Camera Module 3 en 640x480 : l'image 4:3 est rognée dans le capteur 16:9 -> ~52°
    # (66° en 16:9). Version grand-angle : ~85° en 4:3. À vérifier sur votre caméra.
    p.set_defaults(hfov=52.0, gps_log="auto")
    args = p.parse_args(argv)
    args.model = here(args.model)
    args.fallback_model = None if args.fallback_model == "none" else here(args.fallback_model)
    args.photo_dir = here(args.photo_dir)
    args.mail_config = here(args.mail_config)
    args.log_dir = here(args.log_dir)
    if args.gps_log == "auto":
        args.gps_log = None if args.gps == "none" else str(
            Path(args.log_dir) / time.strftime("gps_%Y%m%d_%H%M%S.nmea"))
    elif args.gps_log == "none":
        args.gps_log = None
    return args


# --------------------------------------------------------------------------- outils système

class SdNotify:
    """Protocole sd_notify de systemd (READY, WATCHDOG, STATUS) sans dépendance. Sans
    systemd (lancement à la main), ne fait rien."""

    def __init__(self):
        addr = os.environ.get("NOTIFY_SOCKET")
        self._sock, self._addr, self._last = None, None, 0.0
        if addr and hasattr(socket, "AF_UNIX"):
            self._addr = "\0" + addr[1:] if addr.startswith("@") else addr
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    def send(self, msg: str) -> None:
        if self._sock:
            try:
                self._sock.sendto(msg.encode(), self._addr)
            except OSError:
                pass

    def watchdog(self) -> None:
        now = time.monotonic()
        if now - self._last >= 1.0:
            self.send("WATCHDOG=1")
            self._last = now


def boot_time() -> float | None:
    """Heure (epoch) du dernier démarrage du Pi, pour savoir si victimes.json est de cette
    mission. None si inconnue (Windows/Mac sans psutil)."""
    try:
        with open("/proc/uptime") as f:
            return time.time() - float(f.read().split()[0])
    except OSError:
        pass
    try:
        import psutil
        return psutil.boot_time()
    except Exception:  # noqa: BLE001
        return None


def cpu_temp() -> str:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return f"{int(f.read()) / 1000:.0f}°C"
    except (OSError, ValueError):
        return "-"


def free_mb(path: str) -> float:
    p = Path(path)
    while not p.exists() and p.parent != p:   # dossier pas encore créé : son parent
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 1e6
    except OSError:
        return float("nan")


def setup_logging(log_dir: str) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    out = logging.StreamHandler(sys.stdout)
    out.setFormatter(fmt)
    root.addHandler(out)
    try:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(Path(log_dir) / "drone_victimes.log",
                                                  maxBytes=5_000_000, backupCount=5,
                                                  encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as e:
        root.warning(f"journal fichier impossible dans {log_dir} ({e}) : console seulement")


# --------------------------------------------------------------------------- programme

class Mission:
    def __init__(self, args):
        self.args = args
        self.stop = False
        self.notify = SdNotify()
        self.cam: Camera | None = None

    def open_camera(self) -> None:
        a = self.args
        source = int(a.camera) if a.camera.isdigit() else a.camera
        while not self.stop:
            self.notify.watchdog()
            try:
                self.cam = Camera(source, a.cam_width, a.cam_height, a.cam_fps)
                log.info(f"Caméra {self.cam.name} {self.cam.resolution[0]}x{self.cam.resolution[1]}")
                return
            except Exception as e:  # noqa: BLE001
                log.error(f"Caméra indisponible ({e.__class__.__name__}: {e}) : nouvel essai dans 2 s")
                for _ in range(20):   # 2 s, en restant réactif à l'arrêt et au watchdog
                    if self.stop:
                        return
                    self.notify.watchdog()
                    time.sleep(0.1)

    def close_camera(self) -> None:
        cam, self.cam = self.cam, None
        if cam is not None:
            cam.release()

    def run(self) -> int:
        a = self.args
        log.info(f"Démarrage : modèle {a.model} | secours {a.fallback_model} | GPS {a.gps} | "
                 f"hfov {a.hfov}° | agl {a.agl if a.agl is not None else 'altitude GPS'} | "
                 f"photos {a.photo_dir}")
        self.notify.watchdog()
        detector = ResilientDetector(a.model, a.fallback_model, a.conf, a.iou, a.resize,
                                     a.threads, a.retry_s, log=log.info)
        self.notify.watchdog()
        recorder = VictimRecorder.from_args(a, force=True)
        recorder.log = log.info
        if not a.no_resume:
            log.info(f"Victimes : {recorder.resume(boot_time())}")
        if a.gps_log:
            log.info(f"Journal NMEA : {a.gps_log}")
        # READY avant la caméra : une caméra absente n'est pas une raison pour que systemd
        # tue le programme ; la boucle l'attend (et pingue le watchdog) toute seule.
        self.notify.send("READY=1")

        n = errors_in_a_row = 0
        last_id, fps, t_prev = -1, 0.0, time.perf_counter()
        next_status = time.monotonic()
        res = None
        try:
            while not self.stop:
                self.notify.watchdog()
                try:
                    if self.cam is None:
                        self.open_camera()
                        if self.cam is None:
                            break   # arrêt demandé pendant l'attente de la caméra
                        last_id = -1
                    fid, frame = self.cam.read(last_id, timeout=1.0)
                    if fid == last_id:                     # pas de nouvelle image
                        if self.cam.stale_s > a.camera_timeout:
                            log.error(f"Caméra figée depuis {self.cam.stale_s:.1f} s "
                                      f"({self.cam.last_error or 'pas d’erreur remontée'}) : réouverture")
                            self.close_camera()
                        continue
                    last_id = fid
                    t_frame = self.cam.frame_t             # même horloge que le GPS

                    dets, timings, engine = detector(frame)
                    people = person_filter.filter(dets)
                    res = recorder.process(frame, people, t_frame)
                    n += 1
                    errors_in_a_row = 0

                    now = time.perf_counter()
                    inst = 1.0 / max(now - t_prev, 1e-6)
                    t_prev = now
                    fps = inst if n == 1 else 0.9 * fps + 0.1 * inst
                    if time.monotonic() >= next_status:
                        next_status = time.monotonic() + a.status_every
                        self.status_line(n, fps, engine, timings, people, recorder, res)
                        recorder.save()   # positions affinées -> victimes.json
                    if a.max_frames and n >= a.max_frames:
                        break
                except Exception:  # noqa: BLE001  filet de sécurité : jamais d'arrêt sur une image
                    errors_in_a_row += 1
                    log.error(f"ERREUR boucle principale ({errors_in_a_row} d'affilée) :\n"
                              f"{traceback.format_exc()}")
                    if errors_in_a_row >= 50:
                        raise   # quelque chose est cassé pour de bon : systemd relance
                    time.sleep(0.05)
        finally:
            self.close_camera()
            detector.close()
            recorder.close()
            self.summary(n, recorder)
        return 0

    def status_line(self, n, fps, engine, timings, people, recorder, res) -> None:
        a = self.args
        gps = getattr(recorder.gps, "status", "aucun")
        fix = "fix" if res is not None and res.gps is not None else "pas de fix"
        free = free_mb(a.photo_dir)
        line = (f"[{n:6d}] {fps:5.1f} img/s | moteur {engine or 'AUCUN'} "
                f"inf {timings.infer_ms:5.1f} ms | personnes {len(people)} | "
                f"victimes {len(recorder.victims)} | GPS {fix} ({gps}) | {cpu_temp()} | "
                f"SD {free:.0f} Mo")
        if recorder.errors:
            line += f" | erreurs victimes {recorder.errors}"
        log.info(line)
        if free < a.min_free_mb:
            log.warning(f"Carte SD presque pleine : {free:.0f} Mo libres")
        self.notify.send(f"STATUS={fps:.1f} img/s, {engine}, {len(recorder.victims)} victime(s)")

    def summary(self, n, recorder) -> None:
        log.info(f"Arrêt après {n} images. {len(recorder.victims)} victime(s) :")
        for v in recorder.victims:
            pos = f"{v.lat:.7f}, {v.lon:.7f}" if v.lat is not None else "position inconnue"
            sig = f" ±{v.sigma:.0f} m" if v.sigma is not None else ""
            log.info(f"  #{v.id}  {pos}{sig}  photo {v.photo}")


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_dir)
    mission = Mission(args)

    def on_signal(signum, _frame):
        log.info(f"Signal {signal.Signals(signum).name} : arrêt propre")
        mission.stop = True
    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)   # systemctl stop
    try:
        return mission.run()
    except Exception:  # noqa: BLE001
        log.critical(f"ARRÊT sur erreur fatale (systemd va relancer) :\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
