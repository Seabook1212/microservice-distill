#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  tt|sn|re2ob) ;;
  *) printf 'Usage: %s tt|sn|re2ob\n' "$0" >&2; exit 2 ;;
esac
if [[ -n "${CACHE_DIR:-}" && -n "${TEACHER_CACHE:-}" ]]; then
  printf 'Use either an existing modality CACHE_DIR or TEACHER_CACHE to match windows.\n' >&2
  exit 2
fi

python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
batch_size="${BATCH_SIZE:-16}"
mkdir -p artifacts
out="$(mktemp -d "artifacts/$app-oredge.XXXXXX")"
cache="${CACHE_DIR:-$out/cache}"
printf 'OrEdge outputs in %s\n' "$out"

if [[ -z "${CACHE_DIR:-}" ]]; then
  options=()
  if [[ -n "${DATA_ROOT:-}" ]]; then options+=(--data-root "$DATA_ROOT"); fi
  if [[ -n "${MAX_TEMPLATES:-}" ]]; then options+=(--max-templates "$MAX_TEMPLATES"); fi
  if [[ -n "${SPLIT_POLICY:-}" ]]; then options+=(--split-policy "$SPLIT_POLICY"); fi
  if [[ -n "${TEACHER_CACHE:-}" ]]; then
    options+=(--window-cache "$TEACHER_CACHE")
  else
    options+=(--limit-per-group "${LIMIT_PER_GROUP:-0}" --test-ratio "${TEST_RATIO:-.3}")
    if [[ "$app" == re2ob ]]; then
      options+=(--re2ob-smoke-groups "${RE2OB_SMOKE_GROUPS:-0}")
    fi
  fi
  "$python_bin" -m oredge.cli preprocess --config "configs/$app.json" --cache "$cache" \
    --hawkes-backend "${HAWKES_BACKEND:-scipy}" ${options[@]+"${options[@]}"} 2>&1 | tee "$out/preprocess.log"
fi

"$python_bin" - "$cache" "$app" <<'PY'
import json
import sys
from pathlib import Path

cache, app = sys.argv[1:]
meta = json.loads((Path(cache) / 'metadata.json').read_text())
if meta.get('app') != app.upper() or meta.get('format') != 'eadro_v1':
    sys.exit('CACHE_DIR must be a modality cache for the selected app.')
PY

"$python_bin" -m oredge.cli train --cache "$cache" --output "$out/model" \
  --config "${OREDGE_CONFIG:-configs/oredge.json}" --device "$device" --epochs "${EPOCHS:-20}" \
  --batch-size "$batch_size" --seed "${SEED:-42}" --trace-mode "${TRACE_MODE:-auto}" 2>&1 | tee "$out/train.log"
"$python_bin" -m oredge.cli evaluate --cache "$cache" --checkpoint "$out/model/best.pt" \
  --output "$out/results" --device "$device" --batch-size "$batch_size" 2>&1 | tee "$out/test.log"
printf 'OrEdge report in %s/results/evaluation.json\n' "$out"
