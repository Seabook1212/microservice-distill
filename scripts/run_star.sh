#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  tt|sn|re2ob) ;;
  *) printf 'Usage: %s tt|sn|re2ob\n' "$0" >&2; exit 2 ;;
esac
if [[ -n "${CACHE_DIR:-}" && -n "${EADRO_WINDOW_CACHE:-}" ]] ||
   [[ "$app" == re2ob && -n "${EADRO_WINDOW_CACHE:-}" ]]; then
  printf 'Use either CACHE_DIR or EADRO_WINDOW_CACHE. RE2-OB uses its own case split.\n' >&2
  exit 2
fi
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
batch_size="${BATCH_SIZE:-16}"
raw_args=()
if [[ -n "${DATA_ROOT:-}" ]]; then raw_args+=(--data-root "$DATA_ROOT"); fi

mkdir -p artifacts
out="$(mktemp -d "artifacts/$app-star.XXXXXX")"
cache="${CACHE_DIR:-$out/teacher-cache}"
graphs="${GRAPHS_DIR:-$out/graphs}"
printf 'STAR outputs in %s\n' "$out"
if [[ -z "${CACHE_DIR:-}" ]]; then
  options=(--limit-per-group "${LIMIT_PER_GROUP:-0}")
  if [[ "$app" == re2ob ]]; then
    options+=(--re2ob-smoke-groups "${RE2OB_SMOKE_GROUPS:-0}")
  elif [[ -n "${EADRO_WINDOW_CACHE:-}" ]]; then
    options=(--protocol eadro --eadro-window-cache "$EADRO_WINDOW_CACHE")
  else
    options+=(--protocol eadro --split-policy upstream-random)
  fi
  "$python_bin" -m teacher.cli preprocess --config "configs/$app.json" --cache "$cache" \
    --log-features "${LOG_FEATURES:-levels}" --kpi-normalization "${KPI_NORMALIZATION:-service-zscore}" \
    "${options[@]}" ${raw_args[@]+"${raw_args[@]}"}
fi
"$python_bin" - "$cache" "$app" <<'PY'
import json
import sys
from pathlib import Path

cache, app = sys.argv[1:]
metadata = json.loads((Path(cache) / 'metadata.json').read_text())
if metadata['config']['app'] != app.upper():
    sys.exit('CACHE_DIR contains another dataset.')
PY
if [[ -z "${GRAPHS_DIR:-}" ]]; then
  "$python_bin" -m star.cli prepare --cache "$cache" --output "$graphs" \
    ${raw_args[@]+"${raw_args[@]}"}
fi
"$python_bin" -m star.cli train --cache "$cache" --graphs "$graphs" \
  --config "${STAR_CONFIG:-configs/star.json}" --output "$out/model" --device "$device" \
  --epochs "${EPOCHS:-20}" --batch-size "$batch_size" --seed "${SEED:-42}" \
  --threshold-policy "${THRESHOLD_POLICY:-validation-f1}" 2>&1 | tee "$out/train.log"
"$python_bin" -m star.cli evaluate --cache "$cache" --graphs "$graphs" \
  --checkpoint "$out/model/best.pt" --output "$out/results" --device "$device" \
  --batch-size "$batch_size" 2>&1 | tee "$out/test.log"
printf 'STAR report in %s/results/evaluation.json\n' "$out"
