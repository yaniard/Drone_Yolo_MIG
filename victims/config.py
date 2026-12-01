"""Réglages du module victimes. Surcharge possible par un JSON (--victims-config) qui ne
contient que les champs à changer, ex. {"agl_m": 30, "hfov_deg": 52}.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # --- Caméra (au nadir, sol supposé plan) ---------------------------------------------
    hfov_deg: float = 66.0        # champ horizontal RÉEL de l'image traitée (Camera Module 3 :
                                  # 66° en 16:9 ; en 640x480 l'image est rognée -> ~52°)
    cam_yaw_deg: float = 0.0      # rotation du haut de l'image / avant du drone

    # --- Hauteur au-dessus du sol ----------------------------------------------------------
    agl_m: float | None = None    # hauteur fixe du plan de vol ; None -> altitude GPS - sol
    ground_alt_m: float | None = None  # altitude GPS du sol ; None -> premier fix reçu
    min_agl_m: float = 3.0        # en dessous, pas de position (décollage, atterrissage)

    # --- Test GPS : incertitude sur la position d'une personne ----------------------------
    #   sigma(h)² = sigma_g² + (h * sigma_theta)²
    sigma_g_m: float = 2.5        # GPS par axe (ATGM336H : CEP50 2,5 m -> ~2,1 m)
    use_hdop: bool = True         # sigma_g multiplié par le HDOP quand il dépasse 1
    sigma_theta_deg: float = 3.0  # inclinaison inconnue du drone (pas d'IMU). ~1° avec IMU
    alpha: float = 0.05           # rayon r = C * sqrt(2 ln(1/alpha)) : hors du rayon,
                                  # "différentes" avec un risque alpha (= photo en double)
    gps_max_age_s: float = 2.0    # fix plus vieux -> GPS perdu
    heading_min_speed: float = 1.5  # m/s : cap déduit de la route GPS au-dessus

    # --- Suivi image à image (le test n'est fait qu'UNE fois par personne) ------------------
    min_hits: int = 3             # détections pour confirmer une personne (anti faux positifs)
    max_misses: int = 5           # images manquées avant de l'oublier
    gate_px: float = 20.0
    gate_box_factor: float = 1.0
    gate_no_motion_px: float = 60.0

    # --- Test visuel (dans le rayon) --------------------------------------------------------
    match_method: str = "sift"    # "sift" ou "orb" (plus rapide, moins robuste)
    ctx_px: int = 192             # taille min. du patch autour de la boîte
    ctx_box_factor: float = 6.0   # patch >= facteur x taille de la boîte
    ratio_test: float = 0.8       # test de Lowe
    min_inliers: int = 12         # correspondances cohérentes minimales
    same_tol_px: float = 8.0      # écart max du centre projeté pour "même personne" (px)
    same_tol_box: float = 0.3     #   ... ou fraction de la taille de la boîte si plus grand
    max_keyframes: int = 3        # vues de référence gardées par victime
    max_candidates: int = 8       # victimes comparées au maximum

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        values = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Réglages inconnus : {sorted(unknown)}")
        return cls(**values)
