"""Décodage de la tête YOLO26 / YOLOv8 sur le CPU, à partir des 6 sorties brutes du réseau.

Sur l'accélérateur Hailo, on coupe le réseau juste avant le décodage (les 6 dernières
convolutions de la tête) : le décodage mélange des coordonnées en pixels (0..640) et des
scores (0..1), qui seraient très mal quantifiés en 8 bits dans un même tenseur. Il est fait
ici en NumPy (~1 ms) et produit EXACTEMENT le même tableau que la sortie `output0` de
l'ONNX d'Ultralytics : (1, 4 + nb_classes, N), boîtes cx, cy, w, h en pixels de l'entrée.
Le post-traitement existant (processing.postprocess : seuil + NMS) s'applique donc tel quel.

Pour chaque échelle (stride 8, 16, 32) :
  boîte  (H, W, 4) : distances l, t, r, b au point d'ancrage, en unités de stride
  classe (H, W, nc) : logits -> sigmoïde
  x1 = (ax - l) * s, y1 = (ay - t) * s, x2 = (ax + r) * s, y2 = (ay + b) * s
avec ax = colonne + 0.5, ay = ligne + 0.5.

YOLO26 n'a pas de DFL (reg_max = 1) : les 4 canaux de boîte sont les distances. Pour un
YOLOv8 (64 canaux de boîte, DFL), il faudrait ajouter le softmax du DFL : non géré ici.
"""

import numpy as np

_grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    if (h, w) not in _grids:
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        _grids[(h, w)] = (xs + 0.5, ys + 0.5)
    return _grids[(h, w)]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # stable, pas d'avertissement d'overflow


def split_head_outputs(shapes: list[tuple[int, int, int]], nc: int | None = None):
    """À partir des formes (H, W, C) des 6 sorties, renvoie [(i_boîte, i_classes, H, W), ...]
    trié de la plus fine à la plus grossière échelle, et le nombre de classes."""
    by_size: dict[tuple[int, int], list[int]] = {}
    for i, (h, w, _) in enumerate(shapes):
        by_size.setdefault((h, w), []).append(i)
    if len(by_size) != 3 or any(len(v) != 2 for v in by_size.values()):
        raise ValueError(f"6 sorties attendues (boîte + classes sur 3 échelles), reçu {shapes}")
    pairs = []
    for (h, w) in sorted(by_size, reverse=True):          # 80x80, 40x40, 20x20
        a, b = by_size[(h, w)]
        ca, cb = shapes[a][2], shapes[b][2]
        if ca == cb:
            raise ValueError(f"Impossible de distinguer boîte et classes (2 x {ca} canaux) : "
                             "modèle à 4 classes non géré")
        box, cls = (a, b) if ca == 4 else (b, a) if cb == 4 else (None, None)
        if box is None:
            raise ValueError(f"Aucune sortie à 4 canaux en {h}x{w} : tête avec DFL (YOLOv8) ? "
                             f"Formes reçues : {shapes}")
        pairs.append((box, cls, h, w))
    found_nc = shapes[pairs[0][1]][2]
    if nc is not None and nc != found_nc:
        raise ValueError(f"Le modèle sort {found_nc} classe(s) mais {nc} nom(s) de classe donnés")
    return pairs, found_nc


def decode_head(outputs: list[np.ndarray], imgsz: int, pairs) -> np.ndarray:
    """outputs : les 6 tenseurs en NHWC (1, H, W, C) ou (H, W, C), float.
    pairs : résultat de split_head_outputs. Renvoie (1, 4 + nc, N) float32."""
    boxes, scores = [], []
    for i_box, i_cls, h, w in pairs:
        box = np.asarray(outputs[i_box], dtype=np.float32).reshape(h, w, 4)
        cls = np.asarray(outputs[i_cls], dtype=np.float32).reshape(h, w, -1)
        s = imgsz / h
        ax, ay = _grid(h, w)
        x1, y1 = ax - box[..., 0], ay - box[..., 1]
        x2, y2 = ax + box[..., 2], ay + box[..., 3]
        boxes.append((np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], -1) * s)
                     .reshape(-1, 4))
        scores.append(_sigmoid(cls).reshape(h * w, -1))
    out = np.concatenate([np.concatenate(boxes), np.concatenate(scores)], axis=1)
    return np.ascontiguousarray(out.T[None])
