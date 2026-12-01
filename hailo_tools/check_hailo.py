#!/usr/bin/env python3
"""Test d'acceptation sur le Raspberry Pi : le Hailo-8 donne-t-il les mêmes personnes que le
CPU, à quelle vitesse, et tient-il la durée ? À lancer AVANT de voler.

    python hailo_tools/check_hailo.py                                  # images HERIDAL valid/ si présentes
    python hailo_tools/check_hailo.py --images dossier_ou_video.mp4 --n 50 --stress 2000

Code de sortie 0 si tout va bien, 1 sinon (avec la raison).
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from yolo_pi.detector import Detector  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def frames(source: str, n: int):
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)[:n]
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                yield f.name, img
        return
    cap = cv2.VideoCapture(str(p))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    step = max(1, total // n)
    for i in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if not ok:
            break
        yield f"image {i}", img


def iou(a, b) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    default_imgs = ROOT / "Heridal Human Detection.v14i.yolo26/valid/images"
    p = argparse.ArgumentParser(description="Test du Hailo-8 contre le CPU")
    p.add_argument("--hef", default=str(ROOT / "models/heridal_v1_640.hef"))
    p.add_argument("--onnx", default=str(ROOT / "models/heridal_v1_640.onnx"))
    p.add_argument("--images", default=str(default_imgs if default_imgs.exists()
                                           else ROOT / "video_test.mp4"))
    p.add_argument("--n", type=int, default=50, help="images comparées (défaut 50)")
    p.add_argument("--stress", type=int, default=1000,
                   help="inférences d'affilée sur le Hailo pour tester la stabilité (défaut 1000)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--resize", default="stretch")
    a = p.parse_args()
    problems = []

    print("== 1. Appareil")
    if shutil.which("hailortcli"):
        for cmd in (["hailortcli", "--version"], ["hailortcli", "fw-control", "identify"]):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            print((r.stdout + r.stderr).strip())
            if "HAILO8L" in r.stdout.upper().replace("-", ""):
                print("ATTENTION : c'est un Hailo-8L : il faut un HEF compilé avec --hw-arch hailo8l")
    else:
        problems.append("hailortcli introuvable : sudo apt install hailo-all, puis redémarrer")
        print(problems[-1])

    print("\n== 2. Chargement des modèles")
    try:
        hailo = Detector(a.hef, conf=a.conf, resize=a.resize)
        print(f"Hailo : {a.hef} | entrée {hailo.imgsz} | classes {hailo.names} | "
              f"{hailo.backend.device_info}")
    except Exception as e:  # noqa: BLE001
        print(f"ÉCHEC du chargement du HEF : {e.__class__.__name__}: {e}")
        print("  - ModuleNotFoundError hailo_platform : venv créé sans --system-site-packages ?\n"
              "  - erreur de version : HEF compilé avec un DFC qui ne va pas avec ce HailoRT\n"
              "  - HAILO_OUT_OF_PHYSICAL_DEVICES : un autre programme utilise déjà le Hailo "
              "(sudo systemctl stop drone-victimes)")
        return 1
    cpu = Detector(a.onnx, conf=a.conf, resize=a.resize)

    print(f"\n== 3. Mêmes personnes que le CPU ? ({a.images})")
    n_cpu = n_hailo = found = 0
    t_hailo, t_cpu = [], []
    for name, img in frames(a.images, a.n):
        dh, th = hailo(img)
        dc, tc = cpu(img)
        t_hailo.append(th.infer_ms)
        t_cpu.append(tc.infer_ms)
        n_cpu, n_hailo = n_cpu + len(dc), n_hailo + len(dh)
        found += sum(1 for d in dc if any(iou(d, e) >= 0.5 for e in dh))
    if not t_hailo:
        print(f"Aucune image lue dans {a.images}")
        return 1
    rate = found / n_cpu if n_cpu else 1.0
    print(f"{len(t_hailo)} images | personnes CPU {n_cpu} | Hailo {n_hailo} | "
          f"retrouvées par le Hailo {found}/{n_cpu} ({rate:.0%})")
    print(f"inférence : Hailo {sum(t_hailo) / len(t_hailo):.1f} ms | CPU {sum(t_cpu) / len(t_cpu):.1f} ms")
    if n_cpu == 0:
        print("ATTENTION : aucune personne sur ces images, la comparaison ne prouve rien. "
              "Utiliser --images avec des images HERIDAL (valid/images).")
    elif rate < 0.85:
        problems.append(f"le Hailo ne retrouve que {rate:.0%} des personnes du CPU "
                        "(quantification : recompiler avec plus d'images de calibration)")

    if a.stress:
        print(f"\n== 4. Endurance : {a.stress} inférences d'affilée")
        img = next(frames(a.images, 1))[1]
        t0, errors = time.perf_counter(), 0
        for i in range(a.stress):
            try:
                hailo(img)
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"  erreur à l'inférence {i} : {e}")
        dt = time.perf_counter() - t0
        print(f"{a.stress / dt:.1f} images/s (prétraitement + Hailo + décodage + NMS), {errors} erreur(s)")
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                print(f"température CPU : {int(f.read()) / 1000:.0f}°C")
        except OSError:
            pass
        if errors:
            problems.append(f"{errors} erreur(s) pendant l'endurance")

    hailo.close()
    print("\n== Résultat :", "OK, prêt à voler" if not problems else "PROBLÈMES :")
    for pb in problems:
        print("  -", pb)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
