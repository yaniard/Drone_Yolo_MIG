"""Suivi des détections d'une image à la suivante (même passage du drone).

Chaque piste est prédite dans l'image courante avec le mouvement du sol (motion.py), puis
associée à la détection la plus proche (association gloutonne par distance croissante).
Une piste est confirmée après `min_hits` détections : c'est seulement là qu'on se demande
si c'est une nouvelle victime (registry.py). Les faux positifs isolés de YOLO (cailloux,
sacs) ne déclenchent donc pas de photo.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    box: np.ndarray                  # x1, y1, x2, y2 dans l'image courante
    score: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    victim_id: int | None = None
    matched_now: bool = True         # associée à une détection dans l'image courante
    det_index: int | None = None     # index de cette détection
    kf_slot: int | None = None       # vue de référence de la victime fournie par cette piste
    kf_dist: float = float("inf")    # distance au centre de l'image de cette vue (px)

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def size(self) -> float:
        return float(max(self.box[2] - self.box[0], self.box[3] - self.box[1]))


@dataclass
class Tracker:
    min_hits: int = 3
    max_misses: int = 5
    gate_px: float = 20.0
    gate_box_factor: float = 1.0
    gate_no_motion_px: float = 60.0
    tracks: list[Track] = field(default_factory=list)
    _next_id: int = 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, motion: np.ndarray | None,
               frame_shape: tuple[int, int]) -> list[Track]:
        """Met à jour les pistes. Renvoie celles qui viennent d'être confirmées."""
        h, w = frame_shape[:2]
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        for tr in self.tracks:
            tr.matched_now, tr.det_index = False, None
            if motion is not None:
                cx, cy = tr.center
                bw, bh = tr.box[2] - tr.box[0], tr.box[3] - tr.box[1]
                a, t = motion[:, :2], motion[:, 2]
                ncx, ncy = a @ np.array([cx, cy]) + t
                k = float(np.sqrt(abs(np.linalg.det(a))))   # facteur d'échelle (altitude)
                tr.box = np.array([ncx - k * bw / 2, ncy - k * bh / 2,
                                   ncx + k * bw / 2, ncy + k * bh / 2])

        det_c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        pairs = []
        for i, tr in enumerate(self.tracks):
            gate = max(self.gate_px, self.gate_box_factor * tr.size)
            if motion is None:
                gate += self.gate_no_motion_px
            if len(det_c):
                d = np.linalg.norm(det_c - np.array(tr.center), axis=1)
                pairs += [(d[j], i, j) for j in np.flatnonzero(d <= gate)]
        pairs.sort()
        used_t, used_d = set(), set()
        confirmed = []
        for _, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            tr = self.tracks[i]
            tr.box, tr.score = boxes[j].copy(), float(scores[j])
            tr.hits += 1
            tr.misses = 0
            tr.matched_now, tr.det_index = True, int(j)
            if not tr.confirmed and tr.hits >= self.min_hits:
                tr.confirmed = True
                confirmed.append(tr)

        kept = []
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.misses += 1
            cx, cy = tr.center
            outside = cx < -tr.size or cy < -tr.size or cx > w + tr.size or cy > h + tr.size
            if tr.misses <= self.max_misses and not outside:
                kept.append(tr)
        self.tracks = kept

        for j in range(len(boxes)):
            if j in used_d:
                continue
            tr = Track(self._next_id, boxes[j].copy(), float(scores[j]), det_index=j)
            self._next_id += 1
            if self.min_hits <= 1:
                tr.confirmed = True
                confirmed.append(tr)
            self.tracks.append(tr)
        return confirmed
