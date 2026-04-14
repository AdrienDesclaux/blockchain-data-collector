#!/usr/bin/env bash
# Idempotent VPS bootstrap for the gamma-exposure collector.
#
# Usage (run as root on a fresh Debian/Ubuntu VPS):
#   curl -fsSL <raw-url>/deploy/install.sh | sudo bash
# or:
#   sudo bash deploy/install.sh
#
# Creates a dedicated 'gex' user, clones/updates the repo into /opt/gamma-exposure,
# installs Python deps into a venv, and enables the systemd unit.

set -euo pipefail

REPO_URL="${GEX_REPO_URL:-https://example.invalid/gamma-exposure.git}"
INSTALL_DIR="/opt/gamma-exposure"
SERVICE_USER="gex"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo ">> ensuring OS packages"
apt-get update
apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip git ca-certificates rsync

echo ">> ensuring service user '${SERVICE_USER}'"
if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --create-home --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

echo ">> ensuring install dir ${INSTALL_DIR}"
if [ ! -d "${INSTALL_DIR}/.git" ]; then
    git clone "${REPO_URL}" "${INSTALL_DIR}"
else
    git -C "${INSTALL_DIR}" fetch --all --prune
    git -C "${INSTALL_DIR}" reset --hard origin/main
fi
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${INSTALL_DIR}"

echo ">> creating venv + installing deps"
sudo -u "${SERVICE_USER}" "${PYTHON_BIN}" -m venv "${INSTALL_DIR}/.venv"
sudo -u "${SERVICE_USER}" "${INSTALL_DIR}/.venv/bin/pip" install --upgrade pip
sudo -u "${SERVICE_USER}" "${INSTALL_DIR}/.venv/bin/pip" install -e "${INSTALL_DIR}"

echo ">> preparing data directory"
install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" "${INSTALL_DIR}/data"

echo ">> writing default env file (customise /etc/gamma-exposure.env afterwards)"
if [ ! -f /etc/gamma-exposure.env ]; then
    cat > /etc/gamma-exposure.env <<EOF
GEX_SYMBOLS=BTC,ETH
GEX_DATA_ROOT=${INSTALL_DIR}/data
GEX_DERIBIT_URL=https://www.deribit.com/api/v2
GEX_CADENCE_MIN=5
EOF
    chmod 644 /etc/gamma-exposure.env
fi

echo ">> installing systemd unit"
install -m 644 "${INSTALL_DIR}/deploy/gamma-collector.service" \
    /etc/systemd/system/gamma-collector.service
systemctl daemon-reload
systemctl enable gamma-collector.service
systemctl restart gamma-collector.service

echo ">> smoke test"
sleep 2
systemctl --no-pager --full status gamma-collector.service || true

echo ""
echo "Done. Check logs with:   journalctl -u gamma-collector.service -f"
echo "Check data with:         ls -R ${INSTALL_DIR}/data/"
