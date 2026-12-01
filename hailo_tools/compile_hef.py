#!/usr/bin/env python3
"""Compile le modèle ONNX (YOLO26n HERIDAL) en .hef pour l'accélérateur Hailo-8.

À lancer sur un PC Linux x86-64 (Ubuntu 22.04 conseillé), PAS sur le Raspberry Pi, avec le
Hailo Dataflow Compiler (DFC). Le wheel du DFC se télécharge (compte gratuit) sur le
Hailo Developer Zone. Prendre la version du DFC qui va avec la version de HailoRT installée
sur le Pi (`hailortcli --version` sur le Pi), sinon le HEF sera refusé au chargement.

    python3.10 -m venv venv_dfc && source venv_dfc/bin/activate
    pip install hailo_dataflow_compiler-*.whl onnx opencv-python-headless
    python hailo_tools/compile_hef.py \\
        --calib-dir "Heridal Human Detection.v14i.yolo26/train/images" \\
        --check-dir "Heridal Human Detection.v14i.yolo26/valid/images"
    # -> models/heridal_v1_640.hef + models/heridal_v1_640.meta.json  (à copier sur le Pi)

Ce que fait le script :
  1. coupe le réseau aux 6 dernières convolutions de la tête (boîtes + classes sur 3
     échelles). Le décodage (coordonnées en pixels et scores 0..1 dans un même tenseur)
     se quantifie très mal en 8 bits : il est fait sur le CPU du Pi (yolo_pi/yolo_head.py,
     vérifié identique à la sortie ONNX) ;
  2. ajoute la normalisation /255 dans le réseau : le Pi envoie directement l'image uint8 ;
  3. quantifie en 8 bits avec des images de calibration (les images d'entraînement
     HERIDAL, redimensionnées comme à l'inférence : stretch 640x640, RGB) ;
  4. (option --check-dir) compare le modèle quantifié au modèle flottant sur des images de
     validation : si la quantification fait perdre des personnes, on le voit ICI ;
  5. compile le .hef et écrit le .meta.json (noms des classes, taille d'entrée) que lit
     yolo_pi/backends.py:HailoBackend.
"""

import argparse
import ast
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HEAD_CONV = re.compile(r"^/model\.\d+/cv[23]\.\d+/cv[23]\.\d+\.2/Conv$")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description="ONNX -> HEF (Hailo-8) pour le modèle HERIDAL")
    p.add_argument("--onnx", default=str(ROOT / "models/heridal_v1_640.onnx"))
    p.add_argument("--out", default=None, help="fichier .hef (défaut : même nom que l'ONNX)")
    p.add_argument("--hw-arch", default="hailo8",
                   help="hailo8 (AI HAT+ 26 TOPS) ; hailo8l pour l'AI Kit / AI HAT+ 13 TOPS")
    p.add_argument("--calib-dir", required=True,
                   help="dossier d'images de calibration (les images d'entraînement)")
    p.add_argument("--calib-n", type=int, default=512,
                   help="nombre d'images de calibration (défaut 512 ; 1024 conseillé si la "
                        "RAM le permet : ~5 Go en float32)")
    p.add_argument("--resize", choices=["stretch", "letterbox"], default="stretch",
                   help="comme à l'inférence (HERIDAL : stretch)")
    p.add_argument("--opt-level", type=int, default=None,
                   help="niveau d'optimisation de la quantification du DFC (0-4) ; défaut : "
                        "choisi par le DFC (2 avec GPU et assez d'images)")
    p.add_argument("--check-dir", default=None,
                   help="images de validation : compare quantifié / flottant avant de compiler")
    p.add_argument("--check-n", type=int, default=50)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--build-dir", default=str(ROOT / "hailo_build"),
                   help="fichiers intermédiaires .har (défaut : hailo_build/)")
    return p.parse_args()


def onnx_info(path: str) -> dict:
    import onnx

    m = onnx.load(path)
    meta = {p.key: p.value for p in m.metadata_props}
    inp = m.graph.input[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    ends = [n.name for n in m.graph.node if HEAD_CONV.match(n.name)]
    if len(ends) != 6:
        raise SystemExit(f"6 convolutions de tête attendues, trouvé {len(ends)} : {ends}\n"
                         "Modèle exporté autrement qu'avec Ultralytics (YOLO26 / YOLO11) ?")
    names = ast.literal_eval(meta["names"]) if "names" in meta else {0: "human"}
    fam = re.search(r"YOLO(v?\d+)([nsmlx])", meta.get("description", ""))
    return {
        "input": inp.name, "shape": dims, "end_nodes": ends,
        "names": [names[i] for i in sorted(names)],
        "family": f"yolo{fam.group(1)}{fam.group(2)}".lower() if fam else "unknown",
        "end2end": meta.get("end2end", "False"),
    }


def load_images(folder: str, n: int, size: int, resize: str, seed: int = 0) -> np.ndarray:
    """Images prétraitées EXACTEMENT comme sur le Pi : (n, size, size, 3) RGB, 0..255."""
    import cv2

    from yolo_pi.processing import resize_canvas

    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"Aucune image dans {folder}")
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        canvas, _ = resize_canvas(img, size, resize)
        out.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        if len(out) >= n:
            break
    print(f"  {len(out)} images chargées depuis {folder}")
    return np.stack(out).astype(np.float32)


def detections(outputs, i: int, size: int, conf: float):
    """Sorties du DFC (liste de 6 tableaux NHWC) -> détections de l'image i (repère entrée)."""
    from yolo_pi.processing import LetterboxInfo, postprocess
    from yolo_pi.yolo_head import decode_head, split_head_outputs

    feats = [np.asarray(o)[i] for o in outputs]
    pairs, _ = split_head_outputs([f.shape for f in feats])
    out = decode_head(feats, size, pairs)
    return postprocess(out, LetterboxInfo(1.0, 1.0, 0, 0), (size, size), conf, 0.45)


def iou(a, b) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def check_quantization(runner, images: np.ndarray, size: int, conf: float) -> None:
    from hailo_sdk_client import InferenceContext

    def run(ctx_type):
        with runner.infer_context(ctx_type) as ctx:
            outs = runner.infer(ctx, images)
        return outs if isinstance(outs, (list, tuple)) else [outs]

    ref, q = run(InferenceContext.SDK_FP_OPTIMIZED), run(InferenceContext.SDK_QUANTIZED)
    n_ref = n_q = found = 0
    for i in range(len(images)):
        a, b = detections(ref, i, size, conf), detections(q, i, size, conf)
        n_ref, n_q = n_ref + len(a), n_q + len(b)
        found += sum(1 for d in a if any(iou(d, e) >= 0.5 for e in b))
    rate = found / n_ref if n_ref else 1.0
    print(f"  flottant : {n_ref} personnes | quantifié 8 bits : {n_q} | "
          f"retrouvées par le quantifié : {found}/{n_ref} ({rate:.0%})")
    if rate < 0.9:
        print("  ATTENTION : la quantification perd plus de 10 % des personnes. Essayer plus "
              "d'images de calibration (--calib-n 1024) et --opt-level 2 (GPU conseillé).")


def main():
    a = parse_args()
    from hailo_sdk_client import ClientRunner

    onnx_path = Path(a.onnx)
    out = Path(a.out) if a.out else onnx_path.with_suffix(".hef")
    build = Path(a.build_dir)
    build.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"\W", "_", onnx_path.stem)

    info = onnx_info(str(onnx_path))
    _, c, size, size_w = info["shape"]
    if size != size_w or c != 3:
        raise SystemExit(f"Entrée inattendue {info['shape']}")
    if info["end2end"] not in ("False", "false"):
        print("ATTENTION : modèle exporté en end2end ; la coupe aux convolutions de tête reste valable.")
    print(f"Modèle {onnx_path.name} : {info['family']}, entrée {size}x{size}, "
          f"classes {info['names']}\n  coupe aux nœuds : {info['end_nodes']}")

    t0 = time.time()
    runner = ClientRunner(hw_arch=a.hw_arch)
    print("1/4 Lecture de l'ONNX (parser)")
    runner.translate_onnx_model(str(onnx_path), name, start_node_names=[info["input"]],
                                end_node_names=info["end_nodes"],
                                net_input_shapes={info["input"]: [1, 3, size, size]})
    runner.save_har(str(build / f"{name}_parsed.har"))

    script = "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
    if a.opt_level is not None:
        script += f"model_optimization_flavor(optimization_level={a.opt_level})\n"
    runner.load_model_script(script)

    print(f"2/4 Quantification 8 bits ({a.calib_n} images de calibration)")
    calib = load_images(a.calib_dir, a.calib_n, size, a.resize)
    runner.optimize(calib)
    del calib
    runner.save_har(str(build / f"{name}_quantized.har"))

    if a.check_dir:
        print("3/4 Contrôle : quantifié 8 bits contre flottant")
        try:
            check_quantization(runner, load_images(a.check_dir, a.check_n, size, a.resize, 1),
                               size, a.conf)
        except Exception as e:  # noqa: BLE001  le contrôle ne doit pas empêcher la compilation
            print(f"  contrôle impossible ({e.__class__.__name__}: {e}) : on continue")
    else:
        print("3/4 Contrôle sauté (pas de --check-dir)")

    print(f"4/4 Compilation pour {a.hw_arch} (plusieurs minutes)")
    hef = runner.compile()
    out.write_bytes(hef)
    meta = {"names": info["names"], "family": info["family"], "imgsz": size,
            "source_onnx": onnx_path.name, "hw_arch": a.hw_arch, "end_nodes": info["end_nodes"],
            "input": "uint8 RGB NHWC (normalisation /255 dans le HEF)", "resize": a.resize}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"OK en {(time.time() - t0) / 60:.1f} min -> {out} ({out.stat().st_size / 1e6:.1f} Mo) "
          f"et {out.with_suffix('.meta.json').name}\nCopier ces deux fichiers dans models/ sur le Pi, "
          f"puis : python hailo_tools/check_hailo.py")


if __name__ == "__main__":
    main()
