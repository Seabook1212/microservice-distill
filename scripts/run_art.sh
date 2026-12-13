#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  tt|sn) ;;
  *) printf 'Usage: %s tt|sn\n' "$0" >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
batch_size="${BATCH_SIZE:-16}"
raw_args=()
if [[ -n "${DATA_ROOT:-}" ]]; then raw_args+=(--data-root "$DATA_ROOT"); fi

mkdir -p artifacts
out="$(mktemp -d "artifacts/$app-art.XXXXXX")"
cache="${CACHE_DIR:-$out/teacher-cache}"
printf 'ART outputs in %s\n' "$out"
if [[ -z "${CACHE_DIR:-}" ]]; then
  source=(--split-policy upstream-random)
  limit=(--limit-per-group "${LIMIT_PER_GROUP:-0}")
  if [[ -n "${EADRO_WINDOW_CACHE:-}" ]]; then
    source=(--eadro-window-cache "$EADRO_WINDOW_CACHE")
    limit=()
  fi
  time "$python_bin" -m teacher.cli preprocess --config "configs/$app.json" --cache "$cache" \
    --protocol eadro "${source[@]}" --log-features "${LOG_FEATURES:-levels}" \
    --kpi-normalization "${KPI_NORMALIZATION:-service-zscore}" \
    ${limit[@]+"${limit[@]}"} ${raw_args[@]+"${raw_args[@]}"}
fi
"$python_bin" - "$cache" "$app" <<'PY'
import json
import sys
from pathlib import Path

from teacher.data import MATCHED_WINDOW_POLICIES

cfg = json.loads((Path(sys.argv[1]) / 'metadata.json').read_text())['config']
if (cfg['app'] != sys.argv[2].upper()
        or cfg.get('split_strategy') not in MATCHED_WINDOW_POLICIES.values()):
    sys.exit('ART comparison requires an upstream-random or run-temporal Teacher cache for the selected app.')
PY
time "$python_bin" -m art.cli prepare --cache "$cache" --output "$out/graphs" \
  ${raw_args[@]+"${raw_args[@]}"}
time "$python_bin" -m art.cli train --cache "$cache" --graphs "$out/graphs" \
  --output "$out/model" --device "$device" --epochs "${EPOCHS:-20}" --batch-size "$batch_size" \
  --threshold-policy "${THRESHOLD_POLICY:-validation-f1}" 2>&1 | tee "$out/train.log"
time "$python_bin" -m art.cli evaluate --cache "$cache" --graphs "$out/graphs" \
  --checkpoint "$out/model/best.pt" --output "$out/results" --device "$device" \
  --batch-size "$batch_size" 2>&1 | tee "$out/test.log"
printf 'ART report in %s/results/evaluation.json\n' "$out"
