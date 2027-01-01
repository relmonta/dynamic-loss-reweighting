#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
for stage in sensitivity main stress climatology; do
  echo "=== running stage: ${stage} ==="
  "$PY" -m dbdr.experiments --config "$CONFIG" --stage "$stage"
done
echo "=== aggregating results ==="
"$PY" -m dbdr.aggregate --results-dir results_oneday_2loss
"$PY" scripts/analyze_results.py --results-dir results_oneday_2loss --out-dir results_oneday_2loss/aggregate
