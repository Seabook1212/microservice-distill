#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}" DEVICE="${DEVICE:-auto}"
export EPOCHS="${EPOCHS:-20}" BATCH_SIZE="${BATCH_SIZE:-16}"
export MIN_VALIDATION_F1="${MIN_VALIDATION_F1:-0.995}"
config="${CONFIG:-configs/re2ob.json}"
raw_args=()
if [[ -n "${DATA_ROOT:-}" ]]; then raw_args+=(--data-root "$DATA_ROOT"); fi

mkdir -p artifacts
out="$(mktemp -d artifacts/re2ob-comparison.XXXXXX)"
teacher_cache="${CACHE_DIR:-$out/teacher-cache}"
baseline_cache="${EADRO_CACHE_DIR:-$out/eadro-cache}"
printf 'RE2-OB comparison outputs in %s\n' "$out"

if [[ -z "${CACHE_DIR:-}" ]]; then
  time "$PYTHON_BIN" -m teacher.cli preprocess --config "$config" --cache "$teacher_cache" \
    --limit-per-group "${LIMIT_PER_GROUP:-0}" --re2ob-smoke-groups "${RE2OB_SMOKE_GROUPS:-0}" \
    ${raw_args[@]+"${raw_args[@]}"}
fi
time "$PYTHON_BIN" -m teacher.validate "$teacher_cache"
if [[ -z "${EADRO_CACHE_DIR:-}" ]]; then
  time "$PYTHON_BIN" -m eadro.cli preprocess --config "$config" --cache "$baseline_cache" \
    --window-cache "$teacher_cache" --max-templates "${MAX_TEMPLATES:-32}" \
    --hawkes-backend "${HAWKES_BACKEND:-scipy}" ${raw_args[@]+"${raw_args[@]}"}
fi
"$PYTHON_BIN" - "$teacher_cache" "$baseline_cache" <<'PY'
import json
import sys
from pathlib import Path

from teacher.data import window_identity
from teacher.re2ob import APP, STRATEGY

teacher, eadro = (json.loads((Path(path) / 'metadata.json').read_text()) for path in sys.argv[1:])
if (teacher['config']['app'] != APP or teacher['config'].get('split_strategy') != STRATEGY
        or eadro['app'] != APP or teacher['source_windows'] != eadro['source_windows']
        or teacher['services'] != eadro['services']
        or any(window_identity(json.loads((Path(path) / 'manifest.json').read_text())) != teacher['source_windows']
               for path in sys.argv[1:])):
    sys.exit('Teacher and Eadro must share the exact RE2-OB case manifest and service order.')
PY

graphs="$out/art-graphs"
time "$PYTHON_BIN" -m art.cli prepare --cache "$teacher_cache" --output "$graphs" \
  ${raw_args[@]+"${raw_args[@]}"}
TIMEFORMAT='%3R'
settings=(--device "$DEVICE" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE")
for model in teacher eadro modify art; do
  run="$out/$model"
  mkdir -p "$run"
  cache="$baseline_cache"
  fit_args=(--min-validation-f1 "$MIN_VALIDATION_F1")
  eval_args=()
  case "$model" in
    teacher)
      cache="$teacher_cache"
      fit_args+=(--config "$config")
      ;;
    art)
      cache="$teacher_cache"
      fit_args=(--graphs "$graphs" --threshold-policy validation-f1)
      eval_args=(--graphs "$graphs")
      ;;
    modify)
      fit_args+=(--lr "${MODIFY_LR:-0.001}")
      ;;
  esac
  { time "$PYTHON_BIN" -m "$model.cli" train --cache "$cache" --output "$run/model" \
    "${settings[@]}" "${fit_args[@]}" 2>&1 | tee "$run/train.log"; } 2>"$run/train.seconds"
  { time "$PYTHON_BIN" -m "$model.cli" evaluate --cache "$cache" --checkpoint "$run/model/best.pt" \
    --output "$run/results" --device "$DEVICE" --batch-size "$BATCH_SIZE" \
    ${eval_args[@]+"${eval_args[@]}"} 2>&1 | tee "$run/test.log"; } 2>"$run/test.seconds"
done

CACHE_DIR="$teacher_cache" TEACHER_CHECKPOINT="$out/teacher/model/best.pt" \
  STUDENT_OUTPUT_DIR="$out/students" NODE_CACHE_DIR= bash scripts/compare_students.sh

"$PYTHON_BIN" - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
models = {'teacher': 'teacher', 'student-supervised': 'students/supervised',
          'student-distilled': 'students/lcr', 'eadro': 'eadro', 'modify': 'modify', 'art': 'art'}
matching = ('source_windows', 'windows', 'positive', 'localization_denominator', 'independent_events',
            'batch_size', 'device')
fields = (*matching, 'threshold', 'precision', 'recall', 'f1', 'pr_auc_ap', 'event_recall',
          'top1', 'top3', 'top5', 'mrr', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr',
          'parameters', 'forward_seconds', 'smoke_limit_per_group')
rows = []
for model, folder in models.items():
    run = root / folder
    report = json.loads((run / 'results/evaluation.json').read_text())
    epoch = report['epoch'] if 'epoch' in report else report['checkpoint_epoch'] + 1
    rows.append(dict(model=model, student_mode=Path(folder).name if model.startswith('student-') else '',
                     selected_epoch=epoch,
                     train_seconds=float((run / 'train.seconds').read_text().splitlines()[-1]),
                     test_seconds=float((run / 'test.seconds').read_text().splitlines()[-1]),
                     **{key: report[key] for key in fields}))
for key in matching:
    if len({row[key] for row in rows}) != 1 or rows[0][key] is None:
        sys.exit(f'Test report mismatch: {key}')
with (root / 'comparison.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Comparison table: {root / "comparison.csv"}')
PY
