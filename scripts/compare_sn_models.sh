#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin="${PYTHON_BIN:-.venv/bin/python}"
export DEVICE="${DEVICE:-auto}" EPOCHS="${EPOCHS:-20}" BATCH_SIZE="${BATCH_SIZE:-16}"
export MIN_VALIDATION_F1="${MIN_VALIDATION_F1:-0.995}"
export PYTHON_BIN="$python_bin"
mkdir -p artifacts
out="$(mktemp -d artifacts/sn-models.XXXXXX)"
printf 'SN comparison outputs in %s\n' "$out"

config=configs/sn.json
eadro="$out/eadro"
teacher="$out/teacher"
eadro_cache="${EADRO_CACHE_DIR:-$eadro/cache}"
settings=(--device "$DEVICE" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE"
          --min-validation-f1 "$MIN_VALIDATION_F1")
if [[ -z "${EADRO_CACHE_DIR:-}" ]]; then
  time "$python_bin" -m eadro.cli preprocess --config "$config" --cache "$eadro_cache" \
    --split-policy upstream-random --limit-per-group "${LIMIT_PER_GROUP:-0}"
elif [[ -n "${LIMIT_PER_GROUP:-}" ]]; then
  printf 'LIMIT_PER_GROUP only applies when building a fresh Eadro cache\n' >&2
  exit 2
fi

time "$python_bin" -m teacher.cli preprocess --config "$config" --cache "$teacher/cache" \
  --protocol eadro --eadro-window-cache "$eadro_cache" --log-features levels \
  --kpi-normalization service-zscore
time "$python_bin" -m teacher.validate "$teacher/cache"

TIMEFORMAT='%3R'
for model in eadro teacher; do
  run="$out/$model"
  mkdir -p "$run"
  cache="$run/cache"
  args=()
  if [[ "$model" == eadro ]]; then
    cache="$eadro_cache"
  else
    args+=(--config "$config" --context-localization --temporal-encoder gru --graph-encoder gatv2)
  fi
  { time "$python_bin" -m "$model.cli" train --cache "$cache" --output "$run/model" \
    "${settings[@]}" "${args[@]}" 2>&1 | tee "$run/train.log"; } 2>"$run/train.seconds"
  { time "$python_bin" -m "$model.cli" evaluate --cache "$cache" \
    --checkpoint "$run/model/best.pt" --output "$run/results" --device "$DEVICE" \
    --batch-size "$BATCH_SIZE" 2>&1 | tee "$run/test.log"; } 2>"$run/test.seconds"
done

CACHE_DIR="$teacher/cache" TEACHER_CHECKPOINT="$teacher/model/best.pt" \
  STUDENT_OUTPUT_DIR="$out/students" NODE_CACHE_DIR= bash scripts/compare_students.sh

"$python_bin" - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
fields = ('windows', 'positive', 'localization_denominator', 'precision', 'recall',
          'f1', 'pr_auc_ap', 'event_recall', 'gated_top1', 'gated_top3',
          'gated_top5', 'gated_mrr', 'parameters', 'forward_seconds', 'source_windows',
          'smoke_limit_per_group')
rows = []
for name, folder in [('eadro', 'eadro'), ('teacher', 'teacher'),
                     ('student-supervised', 'students/supervised'),
                     ('student-distilled', 'students/lcr')]:
    run = root / folder
    report = json.loads((run / 'results/evaluation.json').read_text())
    selected_epoch = report['epoch'] if name == 'eadro' else report['checkpoint_epoch'] + 1
    rows.append(dict(model=name, student_mode=Path(folder).name if name.startswith('student-') else '',
                     selected_epoch=selected_epoch,
                     train_seconds=float((run / 'train.seconds').read_text().splitlines()[-1]),
                     test_seconds=float((run / 'test.seconds').read_text().splitlines()[-1]),
                     **{key: report[key] for key in fields}))
for key in ('source_windows', 'windows', 'positive', 'smoke_limit_per_group'):
    if not rows[0]['source_windows'] or len({row[key] for row in rows}) != 1:
        sys.exit(f'SN comparison mismatch: {key}')
with (root / 'comparison.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Comparison table: {root / "comparison.csv"}')
PY
