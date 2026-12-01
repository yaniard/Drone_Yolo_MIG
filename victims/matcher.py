"""Vérification visuelle : la nouvelle détection est-elle au même endroit qu'une victime
déjà vue ?

On ne compare pas les personnes (une dizaine de pixels, vêtements parfois identiques) mais
le SOL AUTOUR : on recale le patch de contexte de la nouvelle détection sur la vue de
référence de la victime (SIFT + test de Lowe + similitude par RANSAC), puis on projette le
centre de la nouvelle détection dans la vue de référence.

  - recalage valable et centre projeté sur la victime   -> SAME (même personne)
  - recalage valable et centre projeté ailleurs          -> DIFFERENT (même zone, autre personne)
  - recalage impossible (sol uniforme, pas de recouvrement) -> INCONCLUSIVE

Le recalage annule l'erreur GPS : deux victimes à 1 m l'une de l'autre deviennent
séparables, là où la position GPS seule ne sépare rien en dessous de ~10 m.
"""

from dataclasses import dataclass

import cv2
import numpy as np

SAME, DIFFERENT, INCONCLUSIVE = "same", "different", "inconclusive"


@dataclass
class Keyframe:
    patch: np.ndarray                 # patch de contexte en niveaux de gris
    center: tuple[float, float]       # position de la personne dans le patch (px)
    box_size: float                   # taille de sa boîte (px)
    pts: np.ndarray                   # (N, 2) points d'intérêt
    desc: np.ndarray | None           # descripteurs


@dataclass
class MatchResult:
    verdict: str
    inliers: int = 0
    distance_px: float = float("inf")  # centre projeté <-> centre de la victime
    tolerance_px: float = 0.0


class VisualVerifier:
    def __init__(self, method: str = "sift", ctx_px: int = 192, ctx_box_factor: float = 6.0,
                 ratio: float = 0.8, min_inliers: int = 12, same_tol_px: float = 8.0,
                 same_tol_box: float = 0.3):
        self.method = method
        if method == "sift":
            self.features = cv2.SIFT_create(nfeatures=800)
            self.norm = cv2.NORM_L2
        elif method == "orb":
            self.features = cv2.ORB_create(nfeatures=1000)
            self.norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"méthode inconnue : {method}")
        self.matcher = cv2.BFMatcher(self.norm)
        self.ctx_px = ctx_px
        self.ctx_box_factor = ctx_box_factor
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.same_tol_px = same_tol_px
        self.same_tol_box = same_tol_box

    def make_keyframe(self, gray: np.ndarray, box: np.ndarray) -> Keyframe:
        h, w = gray.shape[:2]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = float(max(box[2] - box[0], box[3] - box[1]))
        side = int(round(max(self.ctx_px, self.ctx_box_factor * size)))
        sw, sh = min(side, w), min(side, h)
        # Fenêtre décalée pour rester DANS l'image (personne au bord = patch complet quand même,
        # la personne n'y est simplement pas centrée).
        x0 = int(round(min(max(cx - sw / 2, 0), w - sw)))
        y0 = int(round(min(max(cy - sh / 2, 0), h - sh)))
        patch = gray[y0:y0 + sh, x0:x0 + sw].copy()
        kps, desc = self.features.detectAndCompute(patch, None)
        pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
        return Keyframe(patch, (cx - x0, cy - y0), size, pts, desc)

    def compare(self, new: Keyframe, ref: Keyframe) -> MatchResult:
        if new.desc is None or ref.desc is None or len(new.pts) < 4 or len(ref.pts) < 4:
            return MatchResult(INCONCLUSIVE)
        knn = self.matcher.knnMatch(new.desc, ref.desc, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < self.min_inliers:
            return MatchResult(INCONCLUSIVE, len(good))
        src = new.pts[[m.queryIdx for m in good]]
        dst = ref.pts[[m.trainIdx for m in good]]
        thr = max(3.0, 0.015 * max(ref.patch.shape))
        m, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=thr, maxIters=3000,
                                             confidence=0.995)
        n_in = int(inl.sum()) if inl is not None else 0
        if m is None or n_in < self.min_inliers:
            return MatchResult(INCONCLUSIVE, n_in)
        scale = float(np.sqrt(abs(np.linalg.det(m[:, :2]))))
        if not 0.4 <= scale <= 2.5:   # changement d'échelle invraisemblable : faux recalage
            return MatchResult(INCONCLUSIVE, n_in)
        p = m[:, :2] @ np.array(new.center) + m[:, 2]
        dist = float(np.linalg.norm(p - np.array(ref.center)))
        tol = max(self.same_tol_px, self.same_tol_box * ref.box_size)
        if dist <= tol:
            return MatchResult(SAME, n_in, dist, tol)
        if dist >= 2 * tol:
            return MatchResult(DIFFERENT, n_in, dist, tol)
        return MatchResult(INCONCLUSIVE, n_in, dist, tol)

    def compare_victim(self, new: Keyframe, refs: list[Keyframe]) -> MatchResult:
        """Compare à toutes les vues de référence d'une victime. Vues contradictoires
        (une dit SAME, une autre DIFFERENT) -> INCONCLUSIVE : dans le doute, on ne fusionne pas."""
        results = [self.compare(new, r) for r in refs]
        same = [r for r in results if r.verdict == SAME]
        diff = [r for r in results if r.verdict == DIFFERENT]
        if same and diff:
            best = max(same + diff, key=lambda r: r.inliers)
            return MatchResult(INCONCLUSIVE, best.inliers, best.distance_px, best.tolerance_px)
        if same:
            return min(same, key=lambda r: r.distance_px)
        if diff:
            return max(diff, key=lambda r: r.inliers)
        return max(results, key=lambda r: r.inliers) if results else MatchResult(INCONCLUSIVE)
