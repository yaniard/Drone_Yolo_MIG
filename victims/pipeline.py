"""Assemblage : détections (personnes) + GPS -> suivi -> victimes nouvelles ou déjà vues.

    pipe = VictimPipeline(cfg, gps, (largeur, hauteur))
    res = pipe.process(frame_bgr, t, personnes)
    res.new_victims   # victimes apparues dans cette image -> prendre la photo
    res.visible       # (piste, victime ou None) visibles -> annotation
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from .config import Config
from .geo import Georeferencer, LocalFrame
from .gps import GpsState, GpsTrack
from .matcher import VisualVerifier
from .motion import MotionEstimator
from .registry import Decision, Victim, VictimRegistry
from .tracker import Track, Tracker


@dataclass
class FrameResult:
    t: float
    gps: GpsState | None
    visible: list[tuple[Track, Victim | None]]
    decisions: list[Decision] = field(default_factory=list)

    @property
    def new_victims(self) -> list[Victim]:
        return [d.victim for d in self.decisions if d.is_new]


class VictimPipeline:
    def __init__(self, cfg: Config, gps: GpsTrack, frame_size: tuple[int, int]):
        self.cfg = cfg
        self.gps = gps
        self.geo = Georeferencer(frame_size[0], frame_size[1], cfg)
        self.motion = MotionEstimator()
        self.tracker = Tracker(cfg.min_hits, cfg.max_misses, cfg.gate_px, cfg.gate_box_factor,
                               cfg.gate_no_motion_px)
        self.verifier = VisualVerifier(cfg.match_method, cfg.ctx_px, cfg.ctx_box_factor,
                                       cfg.ratio_test, cfg.min_inliers, cfg.same_tol_px,
                                       cfg.same_tol_box)
        self.registry = VictimRegistry(cfg, self.verifier)
        self._prev_gray: np.ndarray | None = None
        self._unplaced: list[Victim] = []   # victimes relues (reprise) sans position locale

    @property
    def victims(self) -> list[Victim]:
        return self.registry.victims

    def restore(self, victims: list[Victim]) -> None:
        """Reprise après redémarrage : victimes relues dans victimes.json (ids 1..N). Leur
        position (lat, lon) est convertie dans le repère local au premier fix GPS."""
        if self.registry.victims:
            raise RuntimeError("restore() doit être appelé avant la première image")
        self.registry.victims.extend(victims)
        self._unplaced = [v for v in victims if v.lat is not None and v.lon is not None]

    def _place_restored(self, gps) -> None:
        if self.geo.frame is None:
            self.geo.frame = LocalFrame(gps.lat, gps.lon)
        for v in self._unplaced:
            v.e, v.n = self.geo.frame.to_en(v.lat, v.lon)
            if v.sigma is None:
                v.sigma = self.cfg.sigma_g_m
            v._w = 1.0 / v.sigma ** 2
            v._wx, v._wy = v._w * v.e, v._w * v.n
        self._unplaced = []

    def _refresh_latlon(self, v: Victim) -> None:
        if v.located:
            ll = self.geo.to_latlon(v.e, v.n)
            if ll:
                v.lat, v.lon = ll

    def process(self, frame_bgr: np.ndarray, t: float, dets) -> FrameResult:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        gps = self.gps.at(t)
        if self._unplaced and gps is not None:
            self._place_restored(gps)

        # Mouvement du sol depuis l'image précédente : sans lui, une personne de ~11 px qui
        # glisse de ~12 px par image ne serait jamais reconnue d'une image à l'autre.
        # Calculé seulement s'il y a quelqu'un à suivre : la plupart des images d'un vol de
        # recherche sont vides, elles ne coûtent alors presque rien.
        motion = None
        if (len(dets) or self.tracker.tracks) and self._prev_gray is not None \
                and self._prev_gray.shape == gray.shape:
            motion, _ = self.motion(self._prev_gray, gray)
        self._prev_gray = gray

        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=float).reshape(-1, 4)
        scores = np.array([d.score for d in dets], dtype=float)
        confirmed = self.tracker.update(boxes, scores, motion, gray.shape)

        # Heure GPS (UTC) de préférence : l'horloge du Pi peut être fausse sans réseau.
        utc = gps.utc if gps is not None and gps.utc is not None else datetime.now(timezone.utc)
        decisions = []
        for tr in confirmed:   # le test n'est fait qu'une fois par personne, à sa confirmation
            busy = {o.victim_id for o in self.tracker.tracks
                    if o is not tr and o.matched_now and o.victim_id is not None}
            obs = self.geo.locate(*tr.center, gps)
            kf = self.verifier.make_keyframe(gray, tr.box)
            dec = self.registry.resolve(obs, kf, t, utc, busy)
            tr.victim_id = dec.victim.id
            tr.kf_slot, tr.kf_dist = dec.kf_slot, self._center_dist(tr, gray.shape)
            self._refresh_latlon(dec.victim)
            decisions.append(dec)

        just = {tr.id for tr in confirmed}
        visible = []
        for tr in self.tracker.tracks:
            if not tr.matched_now:
                continue
            v = self.registry.get(tr.victim_id) if tr.victim_id else None
            if v is not None and tr.id not in just:
                v.observe(self.geo.locate(*tr.center, gps), t)
                self._refresh_latlon(v)
                # La personne entre souvent par le bord de l'image : on remplace sa vue de
                # référence par une vue plus centrée (plus de sol commun lors d'une revisite).
                d = self._center_dist(tr, gray.shape)
                if tr.kf_slot is not None and tr.kf_slot < len(v.keyframes) and d < tr.kf_dist - 40:
                    v.keyframes[tr.kf_slot] = self.verifier.make_keyframe(gray, tr.box)
                    tr.kf_dist = d
            visible.append((tr, v))
        return FrameResult(t, gps, visible, decisions)

    @staticmethod
    def _center_dist(tr: Track, shape) -> float:
        cx, cy = tr.center
        return float(np.hypot(cx - shape[1] / 2, cy - shape[0] / 2))
