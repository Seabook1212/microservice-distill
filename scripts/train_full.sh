#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  sn|tt) ;;
  *) printf 'Usage: %s sn|tt\n' "$0" >&2; exit 2 ;;
esac
config="configs/$app.json"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
protocol="${PROTOCOL:-run}"
log_args=()
if [[ -n "${LOG_FEATURES:-}" ]]; then
  log_args+=(--log-features "$LOG_FEATURES")
fi
if [[ -n "${KPI_NORMALIZATION:-}" ]]; then
  log_args+=(--kpi-normalization "$KPI_NORMALIZATION")
fi
if [[ -n "${DEV_VAL_FOLD:-}" ]]; then
  log_args+=(--development-fold "$DEV_VAL_FOLD")
fi
if [[ -n "${EADRO_WINDOW_CACHE:-}" ]]; then
  if [[ -n "${CACHE_DIR:-}" || -n "${DEV_VAL_FOLD:-}" ]]; then
    printf 'Use EADRO_WINDOW_CACHE with fresh preprocessing and no development fold\n' >&2
    exit 2
  fi
  log_args+=(--eadro-window-cache "$EADRO_WINDOW_CACHE")
fi
mkdir -p artifacts
work_dir="$(mktemp -d artifacts/"$app"-full.XXXXXX)"
cache="${CACHE_DIR:-$work_dir/cache}"
model="$work_dir/model"
printf '%s full-window outputs in %s\n' "$app" "$work_dir"

if [[ -n "${CACHE_DIR:-}" ]]; then
  "$python_bin" - "$cache" "$config" "$protocol" "${LOG_FEATURES:-}" "${DEV_VAL_FOLD:-}" "${KPI_NORMALIZATION:-}" <<'PY'
import json
import sys
from pathlib import Path
from teacher.data import check_cache_protocol, protocol_config

metadata = json.loads((Path(sys.argv[1]) / 'metadata.json').read_text())
config = protocol_config(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
check_cache_protocol(metadata)
if metadata['config'].get('protocol', 'run') != sys.argv[3]:
    sys.exit('Cache protocol mismatch')
for key in ('app', 'data_root', 'window_seconds', 'slice_seconds', 'stride_seconds',
            'positive_overlap', 'trace_shift_seconds', 'log_shift_seconds', 'bidirectional'):
    if metadata['config'].get(key) != config.get(key):
        sys.exit(f'Cache configuration mismatch: {key}')
expected_logs = sys.argv[4] or config.get('log_features', 'levels')
if metadata['config'].get('log_features', 'levels') != expected_logs:
    sys.exit('Cache log feature mode mismatch')
if sys.argv[5] and metadata['config'].get('development_fold') != int(sys.argv[5]):
    sys.exit('Cache development fold mismatch')
expected_kpi = sys.argv[6] or config.get('kpi_normalization', 'global-log1p')
if metadata['config'].get('kpi_normalization', 'global-log1p') != expected_kpi:
    sys.exit('Cache KPI normalization mismatch')
if metadata['smoke_limit_per_group'] != 0:
    sys.exit('Full-window training requires a cache built without --limit-per-group')
PY
else
  time "$python_bin" -m teacher.cli preprocess --config "$config" --cache "$cache" --protocol "$protocol" ${log_args[@]+"${log_args[@]}"}
fi
time "$python_bin" -m teacher.validate "$cache"
train_args=()
if [[ -n "${EPOCHS:-}" ]]; then
  train_args+=(--epochs "$EPOCHS")
fi
if [[ "${STATIC_TOPOLOGY:-0}" == 1 ]]; then
  train_args+=(--static-topology)
fi
if [[ "${CONTEXT_LOCALIZATION:-0}" == 1 ]]; then
  train_args+=(--context-localization)
fi
if [[ -n "${MIN_VALIDATION_F1:-}" ]]; then
  train_args+=(--min-validation-f1 "$MIN_VALIDATION_F1")
fi
if [[ -n "${BATCH_SIZE:-}" ]]; then
  train_args+=(--batch-size "$BATCH_SIZE")
fi
time "$python_bin" -m teacher.cli train --config "$config" --cache "$cache" \
  --output "$model" --device "$device" ${train_args[@]+"${train_args[@]}"}
checkpoint="$model/best.pt"
if [[ -n "${MAX_VALIDATION_FPR:-}" ]]; then
  time "$python_bin" -m teacher.cli calibrate --cache "$cache" --checkpoint "$checkpoint" \
    --output "$work_dir/calibrated" --device "$device" --max-validation-fpr "$MAX_VALIDATION_FPR"
  checkpoint="$work_dir/calibrated/best.pt"
fi
time "$python_bin" -m teacher.cli evaluate --cache "$cache" --checkpoint "$checkpoint" \
  --output "$work_dir/results" --device "$device"
