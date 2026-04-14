#!/usr/bin/env bash
# Daily uptime + row-count summary for the last 24 h of collector runs.
# Prints a short report to stdout — wire to cron + email or Discord webhook.
#
# Example:
#   0 6 * * *  /opt/gamma-exposure/deploy/daily_report.sh

set -euo pipefail

DATA="${GEX_DATA_ROOT:-/opt/gamma-exposure/data}"
DUCKDB="${DUCKDB_BIN:-duckdb}"

if [ ! -f "${DATA}/collector_runs.parquet" ]; then
    echo "No health log yet at ${DATA}/collector_runs.parquet"
    exit 0
fi

"${DUCKDB}" -c "
SELECT
    collector,
    symbol,
    COUNT(*)                                AS runs,
    SUM(status = 'ok')::INT                 AS ok,
    SUM(status = 'fail')::INT               AS fail,
    ROUND(100.0 * SUM(status='ok')/COUNT(*), 2) AS pct_ok,
    ROUND(AVG(latency_ms), 1)               AS avg_ms,
    SUM(rows_written)                       AS rows
FROM read_parquet('${DATA}/collector_runs.parquet')
WHERE ts >= now() - INTERVAL 24 HOUR
GROUP BY 1, 2
ORDER BY 1, 2;
"
