#!/usr/bin/env bash
# Nightly off-VPS backup.
#
# Uses rclone (preferred) to sync the data dir to a remote bucket.
# Install rclone first:   curl https://rclone.org/install.sh | sudo bash
# Then configure a remote: rclone config   (recommend Backblaze B2, ~€0.005/GB/mo)
#
# Example cron entry (as root):
#   15 3 * * *  /opt/gamma-exposure/deploy/backup.sh >> /var/log/gex-backup.log 2>&1

set -euo pipefail

SRC="${GEX_DATA_ROOT:-/opt/gamma-exposure/data}"
REMOTE="${GEX_BACKUP_REMOTE:-b2:gamma-exposure/data}"
LOG_PREFIX="[gex-backup $(date -u +%Y-%m-%dT%H:%M:%SZ)]"

if ! command -v rclone >/dev/null 2>&1; then
    echo "${LOG_PREFIX} rclone not installed"
    exit 1
fi

echo "${LOG_PREFIX} syncing ${SRC} -> ${REMOTE}"
rclone sync "${SRC}" "${REMOTE}" \
    --transfers 4 \
    --checkers 8 \
    --retries 5 \
    --low-level-retries 10 \
    --stats 1m \
    --exclude '*.tmp'

echo "${LOG_PREFIX} done"
