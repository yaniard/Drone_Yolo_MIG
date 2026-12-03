# Modèle « Allongés v1 » : détection de personnes vues de drone (debout, allongées, au loin)

YOLO26n entraîné sur Kaggle (dataset SARD, personnes vues de drone, avec rotations pour les
personnes allongées). Une seule classe : `person`. Entrée 640×640, redimensionnement
**letterbox** (le réglage par défaut de `detect.py`).

Testé sur nos vidéos de drone à basse altitude (cour et jardins, caméra de côté) contre les
autres modèles du projet : c'est celui qui **trouve le plus de monde**, y compris les personnes
allongées et au loin. HERIDAL rate les gens filmés de côté et prend des voitures pour des
personnes ; les modèles COCO ratent les petits.
Point faible : quelques fausses alertes sur des poubelles, poteaux et tables. Monter `--conf`
à 0.35 en enlève une bonne partie.

## Fichiers (tous dans `models/`)

| Fichier | Pour quoi |
|---|---|
| `allonges_640.onnx` | le modèle, pour PC et Raspberry Pi (ONNX Runtime) ; c'est aussi lui qu'on compile pour le Hailo-8 |
| `allonges_ncnn_model_640/` | même modèle au format NCNN (souvent plus rapide sur le CPU du Pi, demande `pip install ncnn`) |
| `allonges_best.pt` | poids PyTorch d'origine, pour réentraîner ou réexporter (autre taille, autre format) |

## L'importer dans un autre dépôt (ex. D100p/Projet_Horus)

Le dépôt doit avoir le dossier `yolo_pi/` et `detect.py` (c'est le cas de Projet_Horus).
Copier les 3 éléments ci-dessus dans son dossier `models/`, rien d'autre à changer :
la taille d'entrée et le nom de la classe sont lus dans le modèle.

```bash
python detect.py --model models/allonges_640.onnx --show                 # caméra
python detect.py --model models/allonges_640.onnx --camera video.mp4 --show
python detect.py --model models/allonges_ncnn_model_640 --conf 0.30      # NCNN sur le Pi
```

## Sur le drone (Raspberry Pi 5 + Hailo-8, `drone_victimes.py`)

1. Compiler le `.hef` sur un PC Linux x86 avec le Hailo Dataflow Compiler (même procédure que
   HERIDAL, même structure de réseau) :
   ```bash
   python hailo_tools/compile_hef.py --onnx models/allonges_640.onnx --calib-dir hailo_build/calib --resize letterbox
   ```
   Cela donne `models/allonges_640.hef` et `models/allonges_640.meta.json` : copier les deux sur le Pi.
2. Lancer avec **`--resize letterbox`** (le défaut de `drone_victimes.py` est `stretch`, réglé pour HERIDAL) :
   ```bash
   python drone_victimes.py --model models/allonges_640.hef --fallback-model models/allonges_640.onnx --resize letterbox
   ```

## Démo sur PC (fenêtre en direct)

```bash
python demo_video.py "chemin/vers/video.mp4"
```
Lance le vrai programme du drone sur la vidéo. Cadre vert = personne suivie ; bord rouge et
« NOUVELLE VICTIME -> photo » = photo prise. Options : `--tiles 3x2` (plus de gens au loin,
plus lent), `--conf 0.35` (moins de fausses alertes), `--stride 1` (toutes les images).
Sans GPS, la démo ne peut éliminer les doublons que par le test visuel : elle prend donc plus
de photos que le drone équipé de son GPS.

Licence des poids : AGPL-3.0 (Ultralytics), comme `yolo26n.pt`.
