#!/usr/bin/env bash
# Installe le service systemd drone-victimes (lancement automatique au démarrage du Pi).
#   bash deploy/install_service.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_NAME="${SUDO_USER:-$USER}"

if [ ! -x "$DIR/.venv/bin/python" ]; then
    echo "Pas de venv dans $DIR/.venv : voir le README (python3 -m venv --system-site-packages .venv)" >&2
    exit 1
fi

sed -e "s|@DIR@|$DIR|g" -e "s|@USER@|$USER_NAME|g" "$DIR/deploy/drone-victimes.service" \
    | sudo tee /etc/systemd/system/drone-victimes.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable drone-victimes.service
sudo systemctl restart drone-victimes.service

echo "Service installé et démarré (utilisateur $USER_NAME, dossier $DIR)."
echo "  journalctl -u drone-victimes -f      # journal en direct"
echo "  systemctl status drone-victimes      # état"
