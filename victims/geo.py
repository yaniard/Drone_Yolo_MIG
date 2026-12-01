"""Test GPS : position au sol d'une personne et rayon de sécurité.

  P̂ = position GPS du drone + décalage au sol du pixel (caméra au nadir, sol plan,
      cap = route GPS)
  sigma(h)² = sigma_g² + (h * sigma_theta)²     (GPS + inclinaison inconnue du drone)
  Deux observations : C² = sigma1² + sigma2²,  D = ||P̂1 - P̂2||
  Rayon de sécurité : r = C * sqrt(2 ln(1/alpha))

  D > r  -> personnes DIFFÉRENTES (risque alpha de se tromper : une photo en double).
  D <= r -> compatibles : c'est le test visuel qui tranche (matcher.py).

Correction par rapport au PDF : r est le quantile d'ordre 1 - alpha (et non alpha) de
||eps2 - eps1||, d'où ln(1/alpha) au lieu de ln(1/(1 - alpha)).
"""

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .config import Config
from .gps import GpsState

EARTH_R = 6378137.0


def security_radius(sigma1: float, sigma2: float, alpha: float) -> float:
    """r = C * sqrt(2 ln(1/alpha)) avec C² = sigma1² + sigma2²."""
    return math.hypot(sigma1, sigma2) * math.sqrt(2.0 * math.log(1.0 / alpha))


def sigma_position(h: float, cfg: Config, hdop: float | None = None) -> float:
    """Écart-type par axe de la position d'une personne : GPS + inclinaison inconnue."""
    sg = cfg.sigma_g_m * (max(1.0, hdop) if cfg.use_hdop and hdop else 1.0)
    return math.hypot(sg, h * math.radians(cfg.sigma_theta_deg))


class LocalFrame:
    """Plan tangent local : (lat, lon) <-> (est, nord) en mètres autour de (lat0, lon0)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self._k = math.cos(math.radians(lat0))

    def to_en(self, lat: float, lon: float) -> tuple[float, float]:
        return (math.radians(lon - self.lon0) * EARTH_R * self._k,
                math.radians(lat - self.lat0) * EARTH_R)

    def to_latlon(self, e: float, n: float) -> tuple[float, float]:
        return (self.lat0 + math.degrees(n / EARTH_R),
                self.lon0 + math.degrees(e / (EARTH_R * self._k)))


@dataclass
class GeoObs:
    """Position estimée d'une personne à un instant."""
    e: float
    n: float
    sigma: float              # écart-type par axe (m)
    lat: float
    lon: float
    t: float
    utc: datetime | None

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.e, self.n])


class Georeferencer:
    def __init__(self, width: int, height: int, cfg: Config):
        self.w, self.h = width, height
        self.f = (width / 2) / math.tan(math.radians(cfg.hfov_deg) / 2)  # focale (px)
        self.cfg = cfg
        self.frame: LocalFrame | None = None
        self.ground_alt = cfg.ground_alt_m
        self._yaw: float | None = None

    def locate(self, u: float, v: float, gps: GpsState | None) -> GeoObs | None:
        """Position au sol du pixel (u, v), ou None sans GPS / hauteur valable."""
        cfg = self.cfg
        if gps is None:
            return None
        if self.frame is None:
            self.frame = LocalFrame(gps.lat, gps.lon)
        if cfg.agl_m is not None:
            h = cfg.agl_m
        elif gps.alt is not None:
            if self.ground_alt is None:
                self.ground_alt = gps.alt   # premier fix = sol : lancer le programme au sol
            h = gps.alt - self.ground_alt
        else:
            return None
        if h < cfg.min_agl_m:
            return None
        speed = gps.speed or 0.0
        if gps.course is not None and speed >= cfg.heading_min_speed:
            self._yaw = math.radians(gps.course)
        yaw = (self._yaw or 0.0) + math.radians(cfg.cam_yaw_deg)

        # Décalage au sol : (droite, avant) dans le repère du drone, puis rotation du cap.
        gsd = h / self.f                              # m par pixel
        right, fwd = (u - self.w / 2) * gsd, (self.h / 2 - v) * gsd
        de = fwd * math.sin(yaw) + right * math.cos(yaw)
        dn = fwd * math.cos(yaw) - right * math.sin(yaw)
        sigma = sigma_position(h, cfg, gps.hdop)
        if self._yaw is None:
            sigma = math.hypot(sigma, math.hypot(de, dn))  # cap inconnu : direction inconnue

        e0, n0 = self.frame.to_en(gps.lat, gps.lon)
        e, n = e0 + de, n0 + dn
        lat, lon = self.frame.to_latlon(e, n)
        return GeoObs(e, n, sigma, lat, lon, gps.t, gps.utc)

    def to_latlon(self, e: float, n: float) -> tuple[float, float] | None:
        return self.frame.to_latlon(e, n) if self.frame else None
