"""Démo sur PC : le vrai programme du drone (drone_victimes.py) sur une vidéo, avec une
fenêtre en direct. Cadre vert = personne suivie ; bord rouge + « NOUVELLE VICTIME -> photo »
= le programme prend la photo. Échap ou fermer la fenêtre : arrêt propre.

    python demo_video.py "C:\\chemin\\video.mp4"

Par défaut : modèle Allongés v1 (models/allonges_640.onnx), image coupée en 2 tuiles
(gens au loin), 1 image sur 2 traitée (le CPU du PC est plus lent que le Hailo), pas de GPS
(test visuel seul), pas de mail. Résultats : resultats_demo/<video>_<heure>/ (photos/ +
victimes.json, video_annotee.mp4, logs/).
"""
import argparse
import dataclasses
import json
import os
import queue
import signal
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

p = argparse.ArgumentParser(description="Démo nouvelles victimes sur une vidéo, en direct")
p.add_argument("video", help="fichier vidéo (mp4, mov...)")
p.add_argument("--model", default="models/allonges_640.onnx", help="modèle ONNX")
p.add_argument("--resize", choices=["letterbox", "stretch"], default="letterbox",
               help="letterbox (défaut) ; stretch pour heridal_v1_640.onnx")
p.add_argument("--conf", default="0.25", help="seuil de confiance (défaut 0.25)")
p.add_argument("--tiles", default="2x1", help="tuiles colonnes x lignes : 1x1, 2x1, 3x2 (défaut 2x1)")
p.add_argument("--stride", type=int, default=2, help="traite 1 image sur N (défaut 2)")
p.add_argument("--min-hits", type=int, default=5, help="détections pour confirmer une personne")
p.add_argument("--max-misses", type=int, default=10, help="images manquées avant de l'oublier")
p.add_argument("--out", default=None, help="dossier des résultats")
a = p.parse_args()

VIDEO = str(Path(a.video).resolve())
TILES = tuple(int(x) for x in a.tiles.lower().split("x"))
STRIDE = max(1, a.stride)
OUT = Path(a.out) if a.out else HERE / "resultats_demo" / f"{Path(VIDEO).stem}_{time.strftime('%H%M%S')}"
OUT.mkdir(parents=True, exist_ok=True)
VCFG = OUT / "reglages_victimes.json"
VCFG.write_text(json.dumps({"min_hits": a.min_hits, "max_misses": a.max_misses}), encoding="utf-8")

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise SystemExit(f"Vidéo illisible : {VIDEO}")
FPS = cap.get(cv2.CAP_PROP_FPS) or 20.0
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

# ---- caméra = la vidéo : une image n'est lue que quand la précédente a été traitée
import yolo_pi.camera as cam  # noqa: E402

_orig_read = cam._OpenCvGrabber.read
CLOCK = {"k": 0, "t_base": None}
CONSUMED = threading.Event()
CONSUMED.set()


def lockstep(self):
    if CLOCK["k"] < N:
        CONSUMED.wait(0.5)
        if not CONSUMED.is_set():
            return False, None
    CONSUMED.clear()
    ok, frame = False, None
    for _ in range(STRIDE):
        ok, frame = _orig_read(self)
        if not ok:
            break
        CLOCK["k"] += 1
    if not ok:
        CLOCK["k"] = max(CLOCK["k"], N)          # fin de la vidéo
    return ok, frame


cam._OpenCvGrabber.read = lockstep

# ---- détection en tuiles : chaque morceau passe dans le modèle, boîtes fusionnées (NMS)
import yolo_pi.resilient as rs  # noqa: E402

_orig_detect = rs.ResilientDetector.__call__
OVERLAP = 0.15


def tiled_call(self, frame):
    cols, rows = TILES
    if (cols, rows) == (1, 1):
        return _orig_detect(self, frame)
    h, w = frame.shape[:2]
    tw, th = int(w / cols * (1 + OVERLAP)), int(h / rows * (1 + OVERLAP))
    found, timings, engine = [], None, None
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, min(int(c * w / cols - (tw - w / cols) / 2), w - tw)) if cols > 1 else 0
            y0 = max(0, min(int(r * h / rows - (th - h / rows) / 2), h - th)) if rows > 1 else 0
            dets, t, eng = _orig_detect(self, frame[y0:y0 + th, x0:x0 + tw])
            timings, engine = timings or t, engine or eng
            found += [dataclasses.replace(d, x1=d.x1 + x0, y1=d.y1 + y0, x2=d.x2 + x0, y2=d.y2 + y0)
                      for d in dets]
    if not found:
        return [], timings, engine
    boxes = [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in found]
    keep = cv2.dnn.NMSBoxes(boxes, [d.score for d in found], 0.0, 0.5)
    return [found[i] for i in np.array(keep).flatten()], timings, engine


rs.ResilientDetector.__call__ = tiled_call

# ---- chaque image traitée : vidéo annotée + envoi à la fenêtre
import victims.photosend as ps  # noqa: E402
import drone_victimes  # noqa: E402

writer = cv2.VideoWriter(str(OUT / "video_annotee.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS / STRIDE, (W, H))
FRAMES: queue.Queue = queue.Queue(maxsize=3)
STATE = {"mission": None, "banner": 0, "last_new": "", "n": 0, "t0": time.monotonic(), "done": False}
_orig_process = ps.VictimRecorder.process


def process(self, frame, people, t=None):
    idx = CLOCK["k"] - 1
    if CLOCK["t_base"] is None:
        CLOCK["t_base"] = time.monotonic()
    t_video = CLOCK["t_base"] + idx / FPS        # le suivi utilise le temps de la vidéo
    try:
        res = _orig_process(self, frame, people, t_video)
        try:
            STATE["n"] += 1
            if res.new_victims:
                STATE["banner"] = int(FPS / STRIDE)
                STATE["last_new"] = ", ".join(f"#{v.id}" for v in res.new_victims)
            speed = STATE["n"] / max(time.monotonic() - STATE["t0"], 1e-6)
            hud = [f"video {idx / FPS:5.1f} s / {N / FPS:.0f} s   ({speed:.1f} img/s)",
                   f"victimes : {len(self.victims)}"]
            if STATE["banner"] > 0:
                hud.append(f"NOUVELLE VICTIME {STATE['last_new']} -> photo")
            img = self.annotate(frame.copy(), res, hud)
            if img.shape[1] != W or img.shape[0] != H:
                img = cv2.resize(img, (W, H))
            if STATE["banner"] > 0:
                cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 255), 8)
                STATE["banner"] -= 1
            writer.write(img)
            try:
                FRAMES.put_nowait(img)
            except queue.Full:
                pass
        except Exception as e:  # noqa: BLE001  (l'affichage ne doit rien casser)
            print("affichage :", e)
        return res
    finally:
        CONSUMED.set()


ps.VictimRecorder.process = process

_orig_open = drone_victimes.Mission.open_camera


def open_camera(self):
    STATE["mission"] = self
    if CLOCK["k"] >= N:                          # fin de la vidéo : on s'arrête
        self.stop = True
        return
    _orig_open(self)


drone_victimes.Mission.open_camera = open_camera
signal.signal = lambda *args, **kw: None         # le programme tourne dans un thread

RESULT = {}


def worker():
    t0 = time.monotonic()
    try:
        RESULT["rc"] = drone_victimes.main([
            "--model", a.model, "--fallback-model", "none", "--resize", a.resize, "--conf", a.conf,
            "--threads", str(max(4, os.cpu_count() or 4)), "--victims-config", str(VCFG),
            "--camera", VIDEO, "--cam-width", str(W), "--cam-height", str(H),
            "--cam-fps", str(int(FPS)), "--camera-timeout", "5",
            "--gps", "none", "--no-mail", "--no-resume",
            "--photo-dir", str(OUT / "photos"), "--log-dir", str(OUT / "logs"),
            "--status-every", "10",
        ])
    finally:
        RESULT["s"] = time.monotonic() - t0
        STATE["done"] = True


# ---- fenêtre
root = tk.Tk()
root.title(f"Horus - {Path(a.model).name} - tuiles {a.tiles} (Echap pour arreter)")
GW = min(W, 1280)
root.geometry(f"{GW}x{int(H * GW / W)}+30+30")
root.configure(bg="black")
label = tk.Label(root, bg="black", fg="white", font=("Segoe UI", 16), text="Chargement du modèle…")
label.pack(fill="both", expand=True)


def stop(*_):
    if STATE["mission"] is not None:
        STATE["mission"].stop = True
    label.config(image="", text="Arrêt en cours…")


root.bind("<Escape>", stop)
root.protocol("WM_DELETE_WINDOW", stop)


def poll():
    img = None
    try:
        while True:
            img = FRAMES.get_nowait()
    except queue.Empty:
        pass
    if img is not None:
        lw, lh = max(label.winfo_width(), 200), max(label.winfo_height(), 120)
        s = min(lw / W, lh / H)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize(
            (int(W * s), int(H * s)), Image.Resampling.BILINEAR)
        label.photo = ImageTk.PhotoImage(pil)
        label.config(image=label.photo, text="")
    if STATE["done"]:
        root.after(1500, root.destroy)
        return
    root.after(15, poll)


threading.Thread(target=worker).start()
root.after(50, poll)
root.mainloop()
while not STATE["done"]:
    time.sleep(0.2)
writer.release()
print(f"Fini : {STATE['n']} images traitées en {RESULT.get('s', 0):.0f} s. Résultats : {OUT}")
