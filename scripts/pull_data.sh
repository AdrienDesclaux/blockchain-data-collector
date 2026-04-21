#!/usr/bin/env bash
# Pull Deribit collection data from the deploy host to the local data/ tree.
#
# Usage:
#   REMOTE_HOST=gamma-server REMOTE_PATH=/opt/gamma-exposure/data scripts/pull_data.sh
#
# Override REMOTE_HOST / REMOTE_PATH / LOCAL_PATH to match your environment.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:?set REMOTE_HOST (e.g. gamma-server)}"
REMOTE_PATH="${REMOTE_PATH:-/opt/gamma-exposure/data}"
LOCAL_PATH="${LOCAL_PATH:-data}"

mkdir -p "$LOCAL_PATH"
echo "Pulling ${REMOTE_HOST}:${REMOTE_PATH}/ -> ${LOCAL_PATH}/"
rsync -avz --delete \
    --include='options_derived/***' \
    --include='ohlcv/***' \
    --include='funding_oi/***' \
    --include='options_chain/***' \
    --include='*/' \
    --exclude='*' \
    "${REMOTE_HOST}:${REMOTE_PATH}/" "${LOCAL_PATH}/"
echo "Done."
