"""appli_victime — visionneuse légère des photos du dossier image_victime.

Pour chaque image : miniature cliquable, données EXIF (date/heure, géolocalisation
GPS) affichées en dessous, et un champ « Nombre de victimes » laissé vide
(à compléter plus tard, hors EXIF).

Deux onglets : « En attente » et « Secourues ». Le bouton « Victimes secourues »
d'une carte écrit "Etat": "secouru" dans le JSON de la détection et déplace la
carte vers l'onglet « Secourues » ; l'état persiste au rafraîchissement.

Lancement :
    python appli_victime.py                 # dossier image_victime (à côté du script)
    python appli_victime.py CHEMIN_DOSSIER  # un autre dossier d'images

Dépendance : Pillow (pip install Pillow). Tkinter est inclus avec Python :
aucune compilation nécessaire.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk, messagebox
import math
import json

try:
    from PIL import ExifTags, Image, ImageOps, ImageTk
except ImportError:
    raise SystemExit("Pillow est requis pour lire les images et l'EXIF : pip install Pillow")

from carte_victimes import CarteVictimes   # onglet « Carte » (OpenStreetMap)


CONFIG = Path.home() / ".horus_dossier.json"
DOSSIER_PAR_DEFAUT = None
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

MINIATURE = (280, 190)   # taille max de la miniature (largeur, hauteur)
LARGEUR_CARTE = 320      # largeur d'une carte -> sert au calcul du nombre de colonnes
ESPACEMENT = 14

# Palette
FOND = "#eef1f5"
CARTE = "#ffffff"
BORDURE = "#d4d9e0"
TEXTE = "#1f2937"
SECONDAIRE = "#6b7280"
ACCENT = "#2563eb"
ACCENT_FONCE = "#1d4ed8"
POLICE = "Segoe UI"

INTERVALLE_RAFRAICHISSEMENT_MS = 5_000

# --------------------------------------------------------------------------- EXIF

def _dms_vers_degres(valeur, ref: str) -> float:
    """Convertit (degrés, minutes, secondes) EXIF en degrés décimaux signés."""
    degres = float(valeur[0]) + float(valeur[1]) / 60 + float(valeur[2]) / 3600
    if str(ref).upper() in ("S", "W"):
        degres = -degres
    return degres


def formater_date(brute) -> str | None:
    """'2025:11:20 14:32:10' -> '20/11/2025 à 14:32:10' (brut si format inconnu)."""
    if not brute:
        return None
    texte = str(brute)
    try:
        return datetime.strptime(texte, "%Y:%m:%d %H:%M:%S").strftime("%d/%m/%Y à %H:%M:%S")
    except ValueError:
        return texte


def formater_gps(gps: tuple[float, float]) -> str:
    lat, lon = gps
    return (f"{abs(lat):.6f}° {'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.6f}° {'E' if lon >= 0 else 'O'}")


def lire_exif(chemin: Path) -> dict:
    resultat = {"date": None, "date_brute": None, "gps": None}
    try:
        with Image.open(chemin) as img:
            exif = img.getexif()
            sous_ifd = exif.get_ifd(34665)
            brute = sous_ifd.get(36867) or sous_ifd.get(36868) or exif.get(306)
            resultat["date_brute"] = str(brute) if brute else None
            resultat["date"] = formater_date(brute)
            gps = exif.get_ifd(34853)
            if all(gps.get(k) is not None for k in (1, 2, 3, 4)):
                resultat["gps"] = gps_valide((_dms_vers_degres(gps[2], gps[1]),
                                                _dms_vers_degres(gps[4], gps[3])))
    except Exception:
        pass
    return resultat


def gps_valide(valeur):
    if isinstance(valeur, dict):
        valeur = (valeur.get("latitude"), valeur.get("longitude"))
    if not isinstance(valeur, (list, tuple)) or len(valeur) != 2:
        return None
    try:
        lat, lon = map(float, valeur)
        if (-90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0, 0)):
            return lat, lon
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def lire_heure(valeur):
    if not isinstance(valeur, str):
        return None
    for fmt in ("%Y-%m-%d-%H-%M-%S", "%Y:%m:%d %H:%M:%S",
                "%Y%m%d_%H%M%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(valeur, fmt)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(valeur)
        return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt
    except ValueError:
        return None


def _persister_etat(chemin_json: Path, data: dict, etat: str) -> None:
    # Relire le fichier d'origine pour conserver les champs du Raspberry.
    copie = json.loads(chemin_json.read_text(encoding="utf-8-sig"))
    copie["Etat"] = etat
    if "'Etat" in copie:
        copie["'Etat"] = etat
    temporaire = chemin_json.with_name(chemin_json.name + ".tmp")
    try:
        temporaire.write_text(json.dumps(copie, indent=4, ensure_ascii=False), encoding="utf-8")
        temporaire.replace(chemin_json)
    finally:
        temporaire.unlink(missing_ok=True)


def score(heure, nb_victimes) -> float:
    if not isinstance(heure, datetime):
        heure = lire_heure(heure)
    if heure is None or nb_victimes is None:
        return 0.0
    delta = max(0, (datetime.now() - heure).total_seconds())
    return min(0.999999, (2/math.pi) * math.atan(delta/3600 * nb_victimes))


def lister_images(dossier: Path, erreurs=None) -> list[tuple[Path, Path, dict, float, dict]]:
    """Une observation = un JPEG et victimes.json dans un même sous-dossier."""
    if erreurs is None:
        erreurs = []
    images = []
    for sous_dossier in sorted(dossier.iterdir()):
        if not sous_dossier.is_dir():
            continue
        try:
            fichiers = sorted(sous_dossier.iterdir())
            photos = [p for p in fichiers if p.is_file() and p.suffix.lower() in EXTENSIONS]
            jsons = [p for p in fichiers if p.is_file() and p.name.lower() in ("victimes.json", "infos.json")]
            if len(photos) != 1 or len(jsons) != 1:
                erreurs.append(f"{sous_dossier.name} : photo ou JSON manquant/ambigu")
                continue
            chm, chemin_json = photos[0], jsons[0]
            data = json.loads(chemin_json.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("JSON non objet")
            # Vérifier que la photo est réellement lisible après synchronisation.
            with Image.open(chm) as img:
                img.verify()
            exif = lire_exif(chm)
            heure = lire_heure(data.get("Heure")) or lire_heure(exif.get("date_brute"))
            source = "détection"
            if heure is None:
                heure = lire_heure(sous_dossier.name[:15])
                source = "réception mail"
            data["Heure"] = heure
            data["_source_heure"] = source
            try:
                nb = data.get("Nombre de victimes", data.get("nombre_victimes"))
                n = float(nb)
                nb = int(n) if n >= 0 and n.is_integer() else None
            except (TypeError, ValueError, OverflowError):
                nb = None
            data["Nombre de victimes"] = nb
            etat = data.get("Etat", data.get("'Etat", data.get("etat", "en_attente")))
            data["Etat"] = "secouru" if str(etat).strip().lower() in ("secouru", "secourue", "secourus", "secourues") else "en_attente"
            data["Localisation"] = gps_valide(data.get("Localisation", data.get("localisation"))) or exif["gps"]
            images.append((chm, chemin_json, exif, score(heure, nb), data))
        except (OSError, ValueError, TypeError, SyntaxError) as exc:
            erreurs.append(f"{sous_dossier.name} : {exc}")
    images.sort(key=lambda t: (t[3], t[4]["Heure"] or datetime.min, t[0].name), reverse=True)
    return images


# ------------------------------------------------------------------------Divers

def ouvrir_avec_systeme(chemin: Path) -> None:
    if sys.platform == "win32":
        os.startfile(chemin)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.run(["open", str(chemin)])
    else:
        subprocess.run(["xdg-open", str(chemin)])


# --------------------------------------------------------------------------- GUI

class AppliVictime(tk.Tk):
    def __init__(self, dossier: Path | None):
        super().__init__()
        try:
            self.iconbitmap(str(Path(__file__).resolve().parent / "img" / "Eye_of_Horus_bw.ico"))
        except tk.TclError:
            pass
        self.dossier = Path(dossier) if dossier else None
        self.cartes_attente: list[tk.Widget] = []
        self.cartes_archives: list[tk.Widget] = []
        self.geometry("1120x720")
        self.minsize(760, 500)
        self.configure(bg=FOND)

        self._configurer_styles()
        self._construire_interface()
        self._job_rafraichissement = None
        self._dernier_scan = None
        self._incomplet = False
        self.charger()
        self.protocol("WM_DELETE_WINDOW", self._quitter)
        self._planifier_rafraichissement()

        # Rechargement automatique toutes les x secondes

    def _planifier_rafraichissement(self) -> None:
        """(Re)planifie le prochain rafraîchissement auto (`after` est one-shot)."""
        if self._job_rafraichissement is not None:
            self.after_cancel(self._job_rafraichissement)
        self._job_rafraichissement = self.after(INTERVALLE_RAFRAICHISSEMENT_MS,
                                                 self._rafraichir_auto)

    def _rafraichir_auto(self) -> None:
        self._job_rafraichissement = None
        try:
            if self.dossier and (self._incomplet or self._dossier_a_change()):
                self.charger()
        except Exception as exc:              # un refresh auto ne doit jamais tuer l'app
            self.lbl_statut.config(text=f"Erreur de synchronisation : {exc}")
            self._incomplet = True
        finally:
            self._planifier_rafraichissement()   # replanification même en cas d'erreur

    def _signature_dossier(self) -> tuple:
        """Empreinte rapide du contenu du dossier : (chemin relatif, taille, mtime)."""
        sig = []
        if self.dossier is not None and self.dossier.is_dir():
            for p in sorted(self.dossier.glob("*/*")):
                if p.is_file() and (p.suffix.lower() in EXTENSIONS or p.name.lower() in ("victimes.json", "infos.json")):
                    st = p.stat()
                    sig.append((str(p.relative_to(self.dossier)), st.st_size, st.st_mtime))
        return (str(self.dossier), self.dossier is not None and self.dossier.is_dir(), tuple(sig))

    def _dossier_a_change(self) -> bool:
        sig = self._signature_dossier()
        change = sig != self._dernier_scan
        self._dernier_scan = sig
        return change

    def _quitter(self) -> None:
        if self._job_rafraichissement is not None:
            self.after_cancel(self._job_rafraichissement)
        self.destroy()

    def _configurer_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")  # look un peu plus moderne que le thème par défaut
        except tk.TclError:
            pass
        style.configure("TFrame", background=FOND)
        style.configure("TLabel", background=FOND, foreground=TEXTE, font=(POLICE, 10))
        style.configure("Titre.TLabel", font=(POLICE, 18, "bold"), foreground=ACCENT)
        style.configure("SousTitre.TLabel", foreground=SECONDAIRE, font=(POLICE, 10))
        style.configure("TButton", font=(POLICE, 10), padding=(12, 6))
        style.configure("Accent.TButton", font=(POLICE, 10, "bold"),
                        foreground="white", background=ACCENT, padding=(14, 6))
        style.map("Accent.TButton",
                  background=[("active", ACCENT_FONCE), ("pressed", ACCENT_FONCE)])

    def _construire_interface(self) -> None:
        entete = ttk.Frame(self)
        entete.pack(fill="x", padx=18, pady=(14, 8))

        entete.columnconfigure(0, weight=1)
        ttk.Label(entete, text="Horus — Reconnaissance de personnes en détresse", style="Titre.TLabel").grid(row=0, column=0, sticky="w")
        # self.lbl_dossier = ttk.Label(entete, text=str(self.dossier), style="SousTitre.TLabel")
        # self.lbl_dossier.grid(row=1, column=0, sticky="w", pady=(2, 0))
        boutons = ttk.Frame(entete)
        boutons.grid(row=0, column=1, rowspan=2, sticky="e")
        ttk.Button(boutons, text="Choisir un dossier…",
                   command=self.choisir_dossier).pack(side="left", padx=4)
        ttk.Button(boutons, text="Rafraîchir", style="Accent.TButton",
                   command=self.charger).pack(side="left", padx=4)
        ttk.Button(boutons, text="Ouvrir le dossier",
                   command=self.ouvrir_dossier).pack(side="left", padx=4)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        self.onglet_attente = ttk.Frame(self.notebook)
        self.onglet_archives = ttk.Frame(self.notebook)
        self.notebook.add(self.onglet_attente, text="En attente")
        self.notebook.add(self.onglet_archives, text="Secourues")
        self.onglet_carte = CarteVictimes(self.notebook)
        self.notebook.add(self.onglet_carte, text="Carte")
        self.canvas_attente, self.interieur_attente = self._creer_zone_defilante(self.onglet_attente)
        self.canvas_archives, self.interieur_archives = self._creer_zone_defilante(self.onglet_archives)

        self.lbl_statut = ttk.Label(self, text="", style="SousTitre.TLabel", anchor="w")
        self.lbl_statut.pack(fill="x", padx=18, pady=(0, 10))

    def _creer_zone_defilante(self, parent) -> tuple[tk.Canvas, ttk.Frame]:
        """Canvas + scrollbar + frame intérieur défilant pour un onglet."""
        canvas = tk.Canvas(parent, bg=FOND, highlightthickness=0)
        barre = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=barre.set)
        barre.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        interieur = ttk.Frame(canvas)
        fenetre = canvas.create_window((0, 0), window=interieur, anchor="nw")
        interieur.bind("<Configure>",
                        lambda e, c=canvas: c.configure(scrollregion=c.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e, c=canvas, f=fenetre: (c.itemconfigure(f, width=e.width),
                                                    self._reorganiser()))
        canvas.bind("<MouseWheel>", self._molette)   # Windows / macOS
        canvas.bind("<Button-4>", self._molette)     # Linux : haut
        canvas.bind("<Button-5>", self._molette)     # Linux : bas
        return canvas, interieur

    # ------------------------------------------------------------------ contenu

    def charger(self) -> None:
        if self.dossier is None or not self.dossier.is_dir():
            self.lbl_statut.config(text="Choisis le dossier photos dans Google Drive." if self.dossier is None else f"Dossier inaccessible : {self.dossier}")
            self._incomplet = self.dossier is not None
            return
        erreurs = []
        try:
            signature = self._signature_dossier()
            images = lister_images(self.dossier, erreurs)
            self._dernier_scan = signature
        except OSError as exc:
            self.lbl_statut.config(text=f"Drive inaccessible : {exc}")
            self._incomplet = True
            return
        self._incomplet = bool(erreurs)
        for zone in (self.interieur_attente, self.interieur_archives):
            for enfant in zone.winfo_children():
                enfant.destroy()
        self.cartes_attente = []
        self.cartes_archives = []
        self.title("Horus")
        attente = [t for t in images if t[4]["Etat"] != "secouru"]
        archives = [t for t in images if t[4]["Etat"] == "secouru"]
        self.onglet_carte.afficher(images)
        if not images:
            ttk.Label(self.interieur_attente, style="SousTitre.TLabel", justify="center",
                      text="En attente des photos et fichiers victimes.json…").grid(padx=40, pady=60)
        for groupe, zone, cartes in ((attente, self.interieur_attente, self.cartes_attente),
                                      (archives, self.interieur_archives, self.cartes_archives)):
            for chemin, chemin_json, exif, score_, data in groupe:
                cartes.append(self._creer_carte(zone, chemin, chemin_json, exif, data,
                                               urgency=math.floor(3*score_)))
        self._reorganiser()
        self._mettre_a_jour_onglets()
        message = f"{len(attente)} en attente — {len(archives)} secourue(s) — {self.dossier}"
        if erreurs:
            message += f" | {len(erreurs)} dossier(s) à vérifier"
            print("\n".join(erreurs), file=sys.stderr)
        self.lbl_statut.config(text=message)

    def _creer_carte(self, parent, chemin: Path, chemin_json: Path, exif: dict, data, urgency=1) -> tk.Frame:
        secouru = data.get('Etat', 'en_attente') == 'secouru'
        if secouru:
            border_color = 'green'
        elif data['Nombre de victimes'] is None or data['Heure'] is None:
            border_color = BORDURE
        elif urgency == 0:
            border_color = 'yellow'
        elif urgency == 1:
            border_color = 'orange'
        else:
            border_color = 'red'
        carte = tk.Frame(parent, bg=border_color, highlightthickness=0, border=3)
        contenu = tk.Frame(carte, bg=CARTE, highlightthickness=0)
        contenu.pack(padx=1, pady=1, fill="both", expand=True)

        # Miniature (clic = ouvrir l'image en grand dans la visionneuse du système)
        photo = None
        try:
            with Image.open(chemin) as img:
                img = ImageOps.exif_transpose(img)  # respecte l'orientation EXIF
                img.thumbnail(MINIATURE, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(img)
        except Exception:
            photo = None
        lbl_photo = tk.Label(contenu, bg=CARTE)
        if photo is not None:
            lbl_photo.config(image=photo, cursor="hand2")
            lbl_photo.image = photo  # conserve la référence (sinon l'image disparaît)
            lbl_photo.bind("<Button-1>", lambda e, p=chemin: ouvrir_avec_systeme(p))
        else:
            lbl_photo.config(text="(aperçu indisponible)", fg=SECONDAIRE, width=36, height=10)
        lbl_photo.pack(padx=10, pady=(10, 6))

        tk.Label(contenu, text=chemin.name, bg=CARTE, fg=TEXTE,
                 font=(POLICE, 10, "bold")).pack(padx=10, anchor="w")
        heure = data['Heure']
        if heure is None:
            texte_heure = "Date : N/A"
        else:
            texte_heure = f"{data['_source_heure'].capitalize()} : {heure:%d/%m/%Y %H:%M:%S}"
        tk.Label(contenu, text=texte_heure, bg=CARTE, fg=SECONDAIRE,
                 font=(POLICE, 9)).pack(padx=10, anchor="w", pady=(2, 0))

        if data['Localisation'] is not None:
            lat, lon = data['Localisation']
            ligne_gps = tk.Frame(contenu, bg=CARTE)
            ligne_gps.pack(padx=10, anchor="w", pady=(2, 0))
            tk.Button(ligne_gps, text=f"GPS : {formater_gps([lat, lon])}", bg=CARTE, fg=ACCENT, bd=0,
                      cursor="hand2", font=(POLICE, 9, "underline"),
                      command=lambda la=lat, lo=lon:
                      webbrowser.open(f"https://www.google.com/maps?q={la},{lo}")
                      ).pack(side="left")
        else:
            tk.Label(contenu, text="GPS : N/A", bg=CARTE, fg=SECONDAIRE,
                     font=(POLICE, 9)).pack(padx=10, anchor="w", pady=(2, 0))

        # Description « nombre de victimes »
        tk.Frame(contenu, bg=BORDURE, height=1).pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(contenu, text="Nombre de victimes détectées :", bg=CARTE, fg=TEXTE,
                 font=(POLICE, 13, "bold")).pack(padx=10, anchor="w")
        tk.Label(contenu, text=str(data['Nombre de victimes']) if data['Nombre de victimes'] is not None else 'N/A', bg=CARTE, fg='red',
                         font=(POLICE, 13, "bold")).pack(padx=10, anchor="w")

        def archive():
            self._basculer_secouru(carte, chemin, chemin_json, exif, data, urgency)

        # Bouton Victimes secourues
        bouton_archive = tk.Button(
            contenu,
            text="Remettre en attente" if secouru else "Victimes secourues",
            command=archive,
            bg="#d9ead3" if secouru else CARTE,
            fg="green" if secouru else TEXTE,
            font=(POLICE, 10, "bold"),
            cursor="hand2"
        )
        bouton_archive.pack(
            padx=10,
            pady=10,
            fill="x"
        )
        return carte

    def _basculer_secouru(self, carte: tk.Frame, chemin: Path, chemin_json: Path,
                        exif: dict, data, urgency: int) -> None:
        """Bascule l'état entre 'en_attente' et 'secouru' (persistance disque + onglet)."""
        secouru = data.get('Etat', 'en_attente') == 'secouru'
        nouvel_etat = 'en_attente' if secouru else 'secouru'
        liste_source = self.cartes_archives if secouru else self.cartes_attente
        liste_cible  = self.cartes_attente if secouru else self.cartes_archives
        zone_cible   = self.interieur_attente if secouru else self.interieur_archives

        try:
            _persister_etat(chemin_json, data, nouvel_etat)
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showerror("HORUS", f"Impossible de modifier le JSON : {exc}", parent=self)
            return
        data['Etat'] = nouvel_etat
        self.onglet_carte.rafraichir()   # la couleur du marqueur change
        if carte in liste_source:
            liste_source.remove(carte)
        carte.destroy()
        nouvelle = self._creer_carte(zone_cible, chemin, chemin_json, exif, data, urgency=urgency)
        liste_cible.append(nouvelle)
        self._reorganiser()
        self._mettre_a_jour_onglets()
        self.lbl_statut.config(text=f"{len(self.cartes_attente)} en attente — "
                                f"{len(self.cartes_archives)} secourue(s) — {self.dossier}")

    def _mettre_a_jour_onglets(self) -> None:
        self.notebook.tab(self.onglet_attente, text=f"En attente ({len(self.cartes_attente)})")
        self.notebook.tab(self.onglet_archives, text=f"Secourues ({len(self.cartes_archives)})")

    # ------------------------------------------------------------------ eventos

    def choisir_dossier(self) -> None:
        initial = self.dossier if self.dossier and self.dossier.is_dir() else Path.home()
        choix = filedialog.askdirectory(parent=self, initialdir=str(initial), title="Choisir le dossier photos de Google Drive", mustexist=True)
        if choix:
            self.dossier = Path(choix)
            self._dernier_scan = None
            self.charger()
            try:
                CONFIG.write_text(json.dumps({"dossier": str(self.dossier)}, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                print(f"Chemin non mémorisé : {exc}", file=sys.stderr)

    def ouvrir_dossier(self) -> None:
        if self.dossier is None or not self.dossier.is_dir():
            self.choisir_dossier()
            return
        try:
            ouvrir_avec_systeme(self.dossier)
        except OSError as exc:
            messagebox.showerror("HORUS", str(exc), parent=self)

    def _reorganiser(self) -> None:
        for canvas, cartes in ((self.canvas_attente, self.cartes_attente),
                               (self.canvas_archives, self.cartes_archives)):
            largeur = canvas.winfo_width()
            if largeur < 50:
                continue
            colonnes = max(1, largeur // (LARGEUR_CARTE + ESPACEMENT))
            for i, carte in enumerate(cartes):
                carte.grid(row=i // colonnes, column=i % colonnes,
                           padx=ESPACEMENT // 2, pady=ESPACEMENT // 2, sticky="n")

    def _molette(self, event) -> None:
        if event.num == 4:
            delta = -1
        elif event.num ==5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        event.widget.yview_scroll(delta, "units")


def main() -> None:
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else DOSSIER_PAR_DEFAUT
    if dossier is None:
        try:
            dossier = Path(json.loads(CONFIG.read_text(encoding="utf-8"))["dossier"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    AppliVictime(dossier).mainloop()


if __name__ == "__main__":
    main()
