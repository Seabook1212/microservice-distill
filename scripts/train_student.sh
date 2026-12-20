#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-lcr}"
case "$mode" in
  lcr|supervised|representation|relation|combined|logits|context|directed|context_directed) ;;
  *) echo 'Usage: train_student.sh lcr|supervised|representation|relation|combined|logits|context|directed|context_directed' >&2; exit 2;;
esac
if [[ "$mode" != supervised || -z "${NODE_CACHE_DIR:-}" ]]; then
  : "${CACHE_DIR:?Set CACHE_DIR to the existing Teacher cache}"
fi
python_bin="${PYTHON_BIN:-.venv/bin/python}"
mkdir -p artifacts
work_dir="$(mktemp -d artifacts/student-"$mode".XXXXXX)"
nodes="${NODE_CACHE_DIR:-$work_dir/nodes}"
printf 'Student outputs: %s\n' "$work_dir"
if [[ -z "${NODE_CACHE_DIR:-}" ]]; then
  TIMEFORMAT='Student node export: %3R s elapsed'
  time "$python_bin" -m student.cli export-nodes --cache "$CACHE_DIR" --output "$nodes"
fi
args=()
if [[ -n "${INFLUENCE:-}" ]]; then args+=(--influence "$INFLUENCE"); fi
if [[ -n "${INFLUENCE_STRENGTH:-}" ]]; then args+=(--influence-strength "$INFLUENCE_STRENGTH"); fi
if [[ -n "${CACHE_DIR:-}" ]]; then args+=(--cache "$CACHE_DIR"); fi
if [[ -n "${TEACHER_CHECKPOINT:-}" ]]; then args+=(--teacher-checkpoint "$TEACHER_CHECKPOINT"); fi
if [[ -n "${TEMPORAL_MODE:-}" ]]; then args+=(--temporal-mode "$TEMPORAL_MODE"); fi
if [[ -n "${TEMPORAL_STEPS:-}" ]]; then
  read -r -a steps <<< "$TEMPORAL_STEPS"
  args+=(--temporal-steps "${steps[@]}")
fi
if [[ -n "${LAMBDA_TEMPORAL:-}" ]]; then args+=(--lambda-temporal "$LAMBDA_TEMPORAL"); fi
if [[ -n "${TEMPORAL_CACHE:-}" ]]; then args+=(--temporal-cache "$TEMPORAL_CACHE"); fi
if [[ -n "${DATA_ROOT:-}" ]]; then args+=(--data-root "$DATA_ROOT"); fi
if [[ -n "${EPOCHS:-}" ]]; then args+=(--epochs "$EPOCHS"); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then args+=(--batch-size "$BATCH_SIZE"); fi
if [[ -n "${MIN_VALIDATION_F1:-}" ]]; then args+=(--min-validation-f1 "$MIN_VALIDATION_F1"); fi
if [[ "${CONTEXT_LOCALIZATION:-0}" == 1 ]]; then args+=(--context-localization); fi
TIMEFORMAT='Student training: %3R s elapsed'
time "$python_bin" -m student.cli train --config "configs/student_$mode.json" --nodes "$nodes" --output "$work_dir/model" --device "${DEVICE:-auto}" "${args[@]}"
TIMEFORMAT='Student test evaluation: %3R s elapsed'
time "$python_bin" -m student.cli evaluate --nodes "$nodes" --checkpoint "$work_dir/model/best.pt" --output "$work_dir/results" --device "${DEVICE:-auto}"
printf 'Student outputs: %s\n' "$work_dir"
