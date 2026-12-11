#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
  printf 'Usage: %s <full-run-directory> [...]\n' "$0" >&2
  exit 2
fi
: "${MAX_VALIDATION_FPR:?Set MAX_VALIDATION_FPR, for example 0.01}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
for run in "$@"; do
  mkdir -p artifacts
  output="$(mktemp -d "artifacts/${run##*/}-calibrated.XXXXXX")"
  printf 'Calibration outputs in %s\n' "$output"
  "$python_bin" -m teacher.cli calibrate --cache "$run/cache" --checkpoint "$run/model/best.pt" \
    --max-validation-fpr "$MAX_VALIDATION_FPR" --device "$device" --output "$output"
  "$python_bin" -m teacher.cli evaluate --cache "$run/cache" --checkpoint "$output/best.pt" \
    --output "$output/results" --device "$device"
done
