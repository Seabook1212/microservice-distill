#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 2 ]]; then
  printf 'Usage: %s EADRO_CACHE TEACHER_RUN_DIR\n' "$0" >&2
  exit 2
fi
cache="$1"
teacher="$2"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-cuda}"
epochs="${EPOCHS:-20}"
batch_size="${BATCH_SIZE:-16}"
min_f1="$("$python_bin" - "$cache" "$teacher" <<'PY'
import json
import sys
from pathlib import Path

from teacher.data import window_identity

cache, teacher = map(Path, sys.argv[1:])
source = json.loads((cache / 'metadata.json').read_text())
target = json.loads((teacher / 'cache/metadata.json').read_text())
report = json.loads((teacher / 'results/evaluation.json').read_text())
identity = source['source_windows']
for directory in (cache, teacher / 'cache'):
    rows = json.loads((directory / 'manifest.json').read_text())
    if window_identity(rows) != identity:
        sys.exit(f'Window manifest differs: {directory}')
if (source['app'] != target['config']['app'] or report.get('source_windows') != identity
        or report.get('smoke_limit_per_group') != source['smoke_limit_per_group']):
    sys.exit('Teacher test report and Eadro cache must use the same dataset and windows')
floor = report.get('min_validation_f1')
print('' if floor is None else floor)
PY
)"
selection_args=()
if [[ -n "$min_f1" ]]; then
  selection_args+=(--min-validation-f1 "$min_f1")
fi

mkdir -p artifacts
out="$(mktemp -d artifacts/modify-compare.XXXXXX)"
printf 'MODIFy outputs in %s\n' "$out"
time "$python_bin" -m modify.cli train --cache "$cache" --output "$out/model" \
  --device "$device" --epochs "$epochs" --batch-size "$batch_size" --seed 42 \
  "${selection_args[@]}" 2>&1 | tee "$out/train.log"
time "$python_bin" -m modify.cli evaluate --cache "$cache" --checkpoint "$out/model/best.pt" \
  --output "$out/results" --device "$device" --batch-size "$batch_size" 2>&1 | tee "$out/test.log"

"$python_bin" - "$teacher" "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

teacher, modify = map(Path, sys.argv[1:])
reports = [json.loads((run / 'results/evaluation.json').read_text()) for run in (teacher, modify)]
for key in ('source_windows', 'windows', 'positive', 'localization_denominator', 'independent_events'):
    if reports[0][key] != reports[1][key]:
        sys.exit(f'Test report mismatch: {key}')
fields = ('device', 'batch_size', 'windows', 'positive', 'localization_denominator',
          'precision', 'recall', 'f1', 'pr_auc_ap', 'event_recall', 'top1', 'gated_top1',
          'gated_top3', 'gated_top5', 'gated_mrr', 'parameters', 'forward_seconds',
          'test_seconds', 'source_windows')
with (modify / 'comparison.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=('model', 'train_seconds', *fields))
    writer.writeheader()
    for name, run, report in zip(('teacher', 'modify'), (teacher, modify), reports, strict=True):
        training = json.loads((run / 'model/training.json').read_text())
        seconds_key = 'training_seconds' if name == 'teacher' else 'seconds'
        writer.writerow(dict(model=name, train_seconds=training[seconds_key],
                             **{key: report[key] for key in fields}))
print(f'Comparison table: {modify / "comparison.csv"}')
PY
