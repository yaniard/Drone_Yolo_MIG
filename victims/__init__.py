"""Victimes : prendre une photo seulement quand une NOUVELLE victime apparaît.

  tracker.py + motion.py  suivi image à image (une personne = un seul test, pas un par image)
  geo.py                  test GPS : rayon de sécurité du PDF
  matcher.py              test visuel dans le rayon : recalage du sol autour de la boîte
  registry.py             décision nouvelle / déjà vue
  pipeline.py             assemblage
  photosend.py            photo + mail à chaque nouvelle victime ; branchement dans detect.py, drone_victimes.py...
  output.py               annotation, photo (EXIF date + GPS), victimes.json
  gps.py                  lecture NMEA (ATGM336H)
"""
