#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-supervised}"
case "$mode" in supervised|representation|relation|combined) ;; *) echo 'Usage: train_student.sh supervised|representation|relation|combined' >&2; exit 2;; esac
: "${CACHE_DIR:?Set CACHE_DIR to the existing Teacher cache}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
mkdir -p artifacts
work_dir="$(mktemp -d artifacts/student-"$mode".XXXXXX)"
nodes="${NODE_CACHE_DIR:-$work_dir/nodes}"
if [[ -z "${NODE_CACHE_DIR:-}" ]]; then
  "$python_bin" -m student.cli export-nodes --cache "$CACHE_DIR" --output "$nodes"
fi
args=()
if [[ -n "${TEACHER_CHECKPOINT:-}" ]]; then args+=(--teacher-checkpoint "$TEACHER_CHECKPOINT"); fi
if [[ -n "${EPOCHS:-}" ]]; then args+=(--epochs "$EPOCHS"); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then args+=(--batch-size "$BATCH_SIZE"); fi
"$python_bin" -m student.cli train --config "configs/student_$mode.json" --nodes "$nodes" --cache "$CACHE_DIR" --output "$work_dir/model" --device "${DEVICE:-auto}" "${args[@]}"
"$python_bin" -m student.cli evaluate --nodes "$nodes" --checkpoint "$work_dir/model/best.pt" --output "$work_dir/results" --device "${DEVICE:-auto}"
printf 'Student outputs: %s\n' "$work_dir"
