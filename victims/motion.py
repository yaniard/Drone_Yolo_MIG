"""Mouvement apparent du sol entre deux images consécutives (mouvement propre du drone).

Indispensable pour suivre de petites personnes : à 5 m/s, 7 images/s et ~6 cm/pixel, le sol
glisse de ~12 px par image, plus que la taille d'une personne (~11 px). Sans compensation,
une même personne ne se recouvrirait jamais d'une image à l'autre.

Méthode : coins de Shi-Tomasi + flux optique de Lucas-Kanade (aller-retour) + similitude
(rotation, échelle, translation) estimée par RANSAC, sur une image réduite à 320 px de large
(précision ~1 px en pleine résolution, largement assez pour le suivi).
"""

import cv2
import numpy as np


class MotionEstimator:
    def __init__(self, max_corners: int = 200, work_width: int = 320, min_inliers: int = 10):
        self.max_corners = max_corners
        self.work_width = work_width
        self.min_inliers = min_inliers

    def __call__(self, prev_gray: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Matrice 2x3 qui envoie les pixels de prev_gray sur ceux de gray, et nombre de
        points cohérents. (None, 0) si l'estimation échoue (sol sans texture, flou...)."""
        s = min(1.0, self.work_width / gray.shape[1])
        if s < 1.0:
            size = (round(gray.shape[1] * s), round(gray.shape[0] * s))
            g0 = cv2.resize(prev_gray, size, interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        else:
            g0, g1 = prev_gray, gray
        p0 = cv2.goodFeaturesToTrack(g0, self.max_corners, 0.01, 6, blockSize=5)
        if p0 is None or len(p0) < self.min_inliers:
            return None, 0
        lk = dict(winSize=(15, 15), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        if p1 is None:
            return None, 0
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        fb = np.linalg.norm((p0 - back).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if good.sum() < self.min_inliers:
            return None, 0
        m, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.0, maxIters=2000,
                                             confidence=0.99)
        if m is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None, 0
        m = m.astype(np.float64)
        m[:, 2] /= s   # translation ramenée à la pleine résolution (similitude : A inchangée)
        return m, int(inl.sum())
