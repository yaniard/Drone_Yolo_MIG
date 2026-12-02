"""carte_victimes — onglet « Carte » de appli_victime.py : les détections sur OpenStreetMap.

Un marqueur (la « goutte » de Google Maps) par détection géolocalisée, de la MÊME couleur
que sa carte dans l'appli :
    rouge / orange / jaune  selon l'urgence (score de l'appli)
    vert                    victimes secourues
    gris                    heure ou nombre de victimes manquant
Le chiffre sur le marqueur = nombre de victimes. Clic sur un marqueur : miniature de la
photo et heure de détection (re-clic : la cache).

Carte interactive : molette = zoom, glisser = déplacer. Elle se cadre toute seule sur les
détections quand une nouvelle apparaît ; sinon elle garde le zoom choisi. « Recentrer »
recadre à la demande. La position vient du JSON (Localisation), sinon de l'EXIF de la photo
(déjà fait par lister_images).

Branchement dans appli_victime.py (4 lignes, voir LISEZMOI.txt) :
    from carte_victimes import CarteVictimes
    self.onglet_carte = CarteVictimes(self.notebook)      # dans _construire_interface
    self.notebook.add(self.onglet_carte, text="Carte")
    self.onglet_carte.afficher(images)                     # dans charger
    self.onglet_carte.rafraichir()                         # dans _basculer_secouru

Dépendance : pip install tkintermapview. Sans elle, l'onglet explique comment l'installer
(l'appli marche comme avant). Les fonds de carte viennent d'internet (OpenStreetMap).
"""

from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk

try:
    import tkintermapview
except ImportError:          # l'appli doit marcher même sans la carte
    tkintermapview = None

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError:
    Image = None

# Mêmes couleurs que AppliVictime._creer_carte (bordure des cartes)
JAUNE, ORANGE, ROUGE, VERT, GRIS = "yellow", "orange", "red", "green", "#d4d9e0"
CONTOUR = {JAUNE: "#8a6d00", ORANGE: "#a64b00", ROUGE: "#7f0000", VERT: "#14532d",
           GRIS: "#6b7280"}
LEGENDE = ((ROUGE, "haute"), (ORANGE, "moyenne"), (JAUNE, "faible"),
           (VERT, "secourues"), (GRIS, "infos manquantes"))

POSITION_PAR_DEFAUT = (46.6, 2.4)   # France, tant qu'aucune détection n'a de position
ZOOM_PAR_DEFAUT = 5
ZOOM_UNE_DETECTION = 17
MARGE_MIN_DEG = 0.0006              # ~60 m autour des détections au cadrage
MINIATURE = (170, 120)
POLICE = "Segoe UI"


def couleur_urgence(data: dict, score: float) -> str:
    """Couleur d'une détection : même règle que la bordure des cartes de l'appli."""
    if data.get("Etat") == "secouru":
        return VERT
    if data.get("Nombre de victimes") is None or data.get("Heure") is None:
        return GRIS
    urgence = math.floor(3 * score)          # comme dans AppliVictime.charger
    return JAUNE if urgence == 0 else ORANGE if urgence == 1 else ROUGE


class CarteVictimes(ttk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self._images: list = []
        self._deja_vues: set[str] = set()     # détections déjà cadrées une fois
        self._points: list[tuple[float, float]] = []
        self._miniatures: dict = {}           # garde les PhotoImage (sinon Tk les efface)
        self.carte = None

        barre = ttk.Frame(self)
        barre.pack(fill="x", pady=(8, 6))
        if tkintermapview is None:
            ttk.Label(self, justify="center",
                      text="Carte indisponible : il manque le module tkintermapview.\n\n"
                           "Dans un terminal :  pip install tkintermapview\n"
                           "puis relancer l'application.").pack(expand=True)
            return
        ttk.Label(barre, text="Urgence :").pack(side="left", padx=(6, 0))
        for couleur, texte in LEGENDE:
            pastille = tk.Canvas(barre, width=14, height=14, highlightthickness=0, bg=self._fond())
            pastille.create_oval(2, 2, 12, 12, fill=couleur, outline=CONTOUR[couleur])
            pastille.pack(side="left", padx=(6, 3))
            ttk.Label(barre, text=texte).pack(side="left", padx=(0, 8))
        ttk.Button(barre, text="Recentrer", command=self.recentrer).pack(side="right", padx=4)
        self.lbl_info = ttk.Label(barre, text="", style="SousTitre.TLabel")
        self.lbl_info.pack(side="right", padx=10)

        self.carte = tkintermapview.TkinterMapView(self, corner_radius=0,
                                                   user_agent="Horus-appli-victime")
        self.carte.pack(fill="both", expand=True)
        self.carte.set_position(*POSITION_PAR_DEFAUT)
        self.carte.set_zoom(ZOOM_PAR_DEFAUT)
        # Tant que l'onglet n'a jamais été affiché, la carte n'a pas sa vraie taille : le
        # cadrage est alors refait dès qu'elle l'a.
        self._cadrage_en_attente = False
        self.carte.bind("<Configure>", self._taille_changee, add="+")

    def _fond(self) -> str:
        try:
            return ttk.Style(self).lookup("TFrame", "background") or "#eef1f5"
        except tk.TclError:
            return "#eef1f5"

    # ------------------------------------------------------------------ affichage

    def afficher(self, images: list) -> None:
        """images : la liste renvoyée par lister_images(), soit des tuples
        (chemin_image, chemin_json, exif, score, data)."""
        self._images = list(images)
        if self.carte is None:
            return
        try:
            self._dessiner()
        except tk.TclError:      # fenêtre en cours de fermeture : rien à dessiner
            pass

    def _dessiner(self) -> None:
        self._effacer_marqueurs()
        self._points = []
        nouvelles = False
        for chemin, _json, _exif, score, data in self._images:
            position = data.get("Localisation")
            if not position:
                continue
            lat, lon = position
            couleur = couleur_urgence(data, score)
            nb = data.get("Nombre de victimes")
            heure = data.get("Heure")
            court = str(nb) if nb is not None else "?"
            detail = (f"{nb if nb is not None else '?'} victime(s)"
                      + (f" · {heure:%d/%m %H:%M}" if heure else "")
                      + (" · secourue(s)" if couleur == VERT else ""))
            marqueur = self.carte.set_marker(
                lat, lon, text=court, text_color="#1f2937", font=(POLICE, 10, "bold"),
                marker_color_outside=couleur, marker_color_circle=CONTOUR[couleur],
                image=self._miniature(chemin), command=self._clic,
                data={"court": court, "detail": detail})
            marqueur.hide_image(True)
            self._points.append((lat, lon))
            cle = str(chemin)
            if cle not in self._deja_vues:
                self._deja_vues.add(cle)
                nouvelles = True
        if nouvelles:                         # 1er affichage ou nouvelle détection
            self.recentrer()
        sans_gps = len(self._images) - len(self._points)
        self.lbl_info.config(text=f"{len(self._points)} sur la carte"
                                  + (f" · {sans_gps} sans GPS" if sans_gps else ""))

    def rafraichir(self) -> None:
        """Redessine (ex. après « Victimes secourues » : la couleur change) sans recadrer."""
        self.afficher(self._images)

    def _taille_changee(self, event) -> None:
        if self._cadrage_en_attente and event.width >= 100 and event.height >= 100:
            self._cadrage_en_attente = False
            self.after(50, self.recentrer)

    def recentrer(self) -> None:
        if self.carte is None:
            return
        if self.carte.winfo_width() < 100 or self.carte.winfo_height() < 100:
            self._cadrage_en_attente = True     # onglet pas encore affiché
        if not self._points:
            self.carte.set_position(*POSITION_PAR_DEFAUT)
            self.carte.set_zoom(ZOOM_PAR_DEFAUT)
            return
        lats = [p[0] for p in self._points]
        lons = [p[1] for p in self._points]
        if len(self._points) == 1:
            self.carte.set_position(lats[0], lons[0])
            self.carte.set_zoom(ZOOM_UNE_DETECTION)
            return
        marge_lat = max(MARGE_MIN_DEG, 0.15 * (max(lats) - min(lats)))
        marge_lon = max(MARGE_MIN_DEG, 0.15 * (max(lons) - min(lons)))
        self.carte.fit_bounding_box((max(lats) + marge_lat, min(lons) - marge_lon),
                                    (min(lats) - marge_lat, max(lons) + marge_lon))

    # ------------------------------------------------------------------ marqueurs

    def _effacer_marqueurs(self) -> None:
        """Comme delete_all_marker() de tkintermapview, mais SANS canvas.update() : cet
        appel traiterait d'autres événements (clics, fermeture de la fenêtre, rafraîchissement)
        au milieu du rechargement de l'appli."""
        canvas = self.carte.canvas
        for m in list(self.carte.canvas_marker_list):
            for item in (m.polygon, m.big_circle, m.canvas_text, m.canvas_icon, m.canvas_image):
                if item is not None:
                    canvas.delete(item)
            m.polygon = m.big_circle = m.canvas_text = m.canvas_icon = m.canvas_image = None
            m.deleted = True
        self.carte.canvas_marker_list.clear()

    def _clic(self, marqueur) -> None:
        cache = not marqueur.image_hidden
        marqueur.hide_image(cache)
        marqueur.set_text(marqueur.data["court"] if cache else marqueur.data["detail"])

    def _miniature(self, chemin: Path):
        if Image is None:
            return None
        try:
            cle = (str(chemin), Path(chemin).stat().st_mtime)
            if cle not in self._miniatures:
                with Image.open(chemin) as img:
                    img = ImageOps.exif_transpose(img)
                    img.thumbnail(MINIATURE, Image.Resampling.LANCZOS)
                    self._miniatures[cle] = ImageTk.PhotoImage(img)
            return self._miniatures[cle]
        except Exception:      # photo illisible : marqueur sans miniature
            return None
