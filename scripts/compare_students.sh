#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${CACHE_DIR:?Set CACHE_DIR to the Teacher graph cache}"
: "${TEACHER_CHECKPOINT:?Set TEACHER_CHECKPOINT to the corresponding best.pt}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
mkdir -p artifacts
if [[ -n "${STUDENT_OUTPUT_DIR:-}" ]]; then
  out="$STUDENT_OUTPUT_DIR"
  mkdir "$out"
else
  out="$(mktemp -d artifacts/student-paired.XXXXXX)"
fi
nodes="${NODE_CACHE_DIR:-$out/nodes}"
printf 'Student comparison outputs in %s\n' "$out"

"$python_bin" - "$CACHE_DIR" "$TEACHER_CHECKPOINT" "$device" <<'PY'
import json
import sys
from pathlib import Path

from student.cli import load_teacher
from teacher.cli import device_for

cache, checkpoint, requested_device = sys.argv[1:]
metadata = json.loads((Path(cache) / 'metadata.json').read_text())
load_teacher(checkpoint, metadata, device_for(requested_device))
print(f"Teacher checkpoint verified. KPI normalization: {metadata['config'].get('kpi_normalization', 'global-log1p')}")
print(f"Window identity: {metadata.get('source_windows')}")
PY

if [[ -z "${NODE_CACHE_DIR:-}" ]]; then
  time "$python_bin" -m student.cli export-nodes --cache "$CACHE_DIR" --output "$nodes"
fi
settings=(--device "$device" --epochs "${EPOCHS:-20}" --batch-size "${BATCH_SIZE:-16}")
for mode in supervised lcr; do
  run="$out/$mode"
  teacher_args=()
  if [[ "$mode" != supervised ]]; then
    teacher_args+=(--teacher-checkpoint "$TEACHER_CHECKPOINT")
    if [[ -n "${INFLUENCE:-}" ]]; then teacher_args+=(--influence "$INFLUENCE"); fi
    if [[ -n "${INFLUENCE_STRENGTH:-}" ]]; then teacher_args+=(--influence-strength "$INFLUENCE_STRENGTH"); fi
  fi
  mkdir -p "$run"
  printf '\nTraining and testing Student %s\n' "$mode"
  { TIMEFORMAT='%3R'; time "$python_bin" -m student.cli train \
    --config "configs/student_$mode.json" --cache "$CACHE_DIR" --nodes "$nodes" \
    --output "$run/model" --context-localization --min-validation-f1 "${MIN_VALIDATION_F1:-0.995}" \
    "${settings[@]}" ${teacher_args[@]+"${teacher_args[@]}"} 2>&1 | tee "$run/train.log"; } 2>"$run/train.seconds"
  { TIMEFORMAT='%3R'; time "$python_bin" -m student.cli evaluate \
    --nodes "$nodes" --checkpoint "$run/model/best.pt" --output "$run/results" \
    --device "$device" --batch-size "${BATCH_SIZE:-16}" 2>&1 | tee "$run/test.log"; } 2>"$run/test.seconds"
done

"$python_bin" - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
fields = ('influence', 'influence_strength', 'windows', 'positive', 'f1', 'precision', 'recall', 'pr_auc_ap', 'event_recall',
          'top1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr', 'forward_seconds',
          'kpi_normalization', 'source_windows', 'source_manifest_sha256', 'min_validation_f1')
rows = []
for mode in ('supervised', 'lcr'):
    run = root / mode
    report = json.loads((run / 'results/evaluation.json').read_text())
    rows.append(dict(mode=mode, selected_epoch=report['checkpoint_epoch'] + 1,
                     train_seconds=float((run / 'train.seconds').read_text()),
                     test_seconds=float((run / 'test.seconds').read_text()),
                     **{key: report[key] for key in fields}))
with (root / 'comparison.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Comparison table: {root / "comparison.csv"}')
PY
