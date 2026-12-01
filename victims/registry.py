"""Registre des victimes et décision "nouvelle victime ou déjà vue".

Pour chaque personne confirmée par le suivi :
  1. Test GPS : distance D à chaque victime connue, rayon r = C * sqrt(2 ln(1/alpha)).
     Hors du rayon de toutes -> NOUVELLE victime (photo).
  2. Dans le rayon d'une ou plusieurs victimes : test visuel (matcher.py).
     Confirmé "même personne" -> victime connue (pas de photo).
     Sinon (différente ou impossible à dire) -> NOUVELLE victime : dans le doute on prend
     la photo, car oublier une victime est pire qu'une photo en double.
  Sans GPS, seul le test visuel est possible : toutes les victimes sont candidates.

Deux personnes vues dans la MÊME image sont forcément différentes : une victime déjà vue
dans l'image courante n'est pas candidate.
"""

import math
from dataclasses import dataclass
from datetime import datetime

from .config import Config
from .geo import GeoObs, security_radius
from .matcher import SAME, Keyframe, MatchResult, VisualVerifier


@dataclass
class Victim:
    id: int
    first_t: float
    last_t: float
    first_utc: datetime | None
    keyframes: list[Keyframe]
    e: float | None = None
    n: float | None = None
    sigma: float | None = None    # écart-type par axe de sa position (m)
    lat: float | None = None
    lon: float | None = None
    n_obs: int = 0
    photo: str | None = None
    _w: float = 0.0               # somme des poids 1/sigma²
    _wx: float = 0.0
    _wy: float = 0.0

    @property
    def located(self) -> bool:
        return self.e is not None

    def observe(self, obs: GeoObs | None, t: float) -> None:
        """Position = moyenne pondérée des observations. Sigma = meilleure observation (on ne
        divise PAS par le nombre d'images : celles d'un même passage ont la même erreur GPS)."""
        self.last_t = max(self.last_t, t)
        self.n_obs += 1
        if obs is None:
            return
        w = 1.0 / obs.sigma ** 2
        self._w += w
        self._wx += w * obs.e
        self._wy += w * obs.n
        self.e, self.n = self._wx / self._w, self._wy / self._w
        self.sigma = obs.sigma if self.sigma is None else min(self.sigma, obs.sigma)


@dataclass
class Decision:
    victim: Victim
    is_new: bool
    reason: str
    match: MatchResult | None = None
    kf_slot: int = 0              # emplacement de la vue de référence ajoutée


class VictimRegistry:
    def __init__(self, cfg: Config, verifier: VisualVerifier):
        self.cfg = cfg
        self.verifier = verifier
        self.victims: list[Victim] = []

    def get(self, victim_id: int) -> Victim:
        return self.victims[victim_id - 1]

    def resolve(self, obs: GeoObs | None, kf: Keyframe, t: float, utc: datetime | None,
                busy: set[int]) -> Decision:
        # 1. Test GPS : victimes dont le rayon de sécurité contient la nouvelle personne
        cands: list[tuple[float, Victim]] = []      # (D / r, victime)
        same_image = []
        for v in self.victims:
            if v.id in busy:
                same_image.append(v)
                continue
            if obs is not None and v.located:
                d = math.hypot(obs.e - v.e, obs.n - v.n)
                r = security_radius(obs.sigma, v.sigma, self.cfg.alpha)
                if d <= r:
                    cands.append((d / r, v))
            else:
                cands.append((math.inf, v))         # pas de position : test visuel seul
        if not cands:
            if not self.victims:
                why = "première victime"
            elif same_image and len(same_image) == len(self.victims):
                why = "vue dans la même image que " + ", ".join(f"#{v.id}" for v in same_image)
            else:
                why = "hors du rayon de toutes les victimes connues"
            return self._new(obs, kf, t, utc, why)

        # 2. Test visuel sur les candidates (les plus proches d'abord)
        cands.sort(key=lambda c: (c[0], -c[1].last_t))
        results = [(v, self.verifier.compare_victim(kf, v.keyframes))
                   for _, v in cands[:self.cfg.max_candidates]]
        same = [(v, m) for v, m in results if m.verdict == SAME]
        if same:
            v, m = min(same, key=lambda r: r[1].distance_px)
            v.observe(obs, t)
            if len(v.keyframes) < self.cfg.max_keyframes:
                v.keyframes.append(kf)
            else:
                v.keyframes[-1] = kf                # garde la 1re vue, rafraîchit la dernière
            return Decision(v, False, f"déjà vue : #{v.id} confirmée visuellement "
                                      f"({m.inliers} correspondances, écart {m.distance_px:.1f} px)",
                            m, len(v.keyframes) - 1)
        ids = ", ".join(f"#{v.id}" for v, _ in results)
        verdicts = {m.verdict for _, m in results}
        if verdicts == {"different"}:
            why = f"visuellement différente de {ids}"
        elif obs is None:   # sans GPS : comparée aux victimes récentes, sans notion de rayon
            why = f"pas reconnue visuellement parmi {ids} (prudence)"
        else:
            why = f"dans le rayon de {ids} mais pas confirmée visuellement (prudence)"
        return self._new(obs, kf, t, utc, why)

    def _new(self, obs, kf, t, utc, why) -> Decision:
        v = Victim(len(self.victims) + 1, t, t, utc, [kf])
        v.observe(obs, t)
        self.victims.append(v)
        return Decision(v, True, f"nouvelle : {why}")
