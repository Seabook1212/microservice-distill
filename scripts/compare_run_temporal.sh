#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  tt|sn) ;;
  *) printf 'Usage: %s tt|sn\n' "$0" >&2; exit 2 ;;
esac
export PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}" DEVICE="${DEVICE:-auto}"
export EPOCHS="${EPOCHS:-20}" BATCH_SIZE="${BATCH_SIZE:-16}"
export MIN_VALIDATION_F1="${MIN_VALIDATION_F1:-0.995}"
config="configs/$app.json"
raw_args=()
if [[ -n "${DATA_ROOT:-}" ]]; then raw_args+=(--data-root "$DATA_ROOT"); fi

mkdir -p artifacts
out="${RESUME_DIR:-$(mktemp -d "artifacts/$app-run-temporal.XXXXXX")}"
baseline_cache="${EADRO_CACHE_DIR:-$out/eadro-cache}"
teacher_cache="$out/teacher/cache"
printf 'Comparison outputs in %s\n' "$out"

modify_run="$out/modify"
if [[ -n "${RESUME_DIR:-}" ]]; then
  "$PYTHON_BIN" - "$out" "$baseline_cache" "$app" "$EPOCHS" "$BATCH_SIZE" "$DEVICE" "$MIN_VALIDATION_F1" <<'PYRESUME'
import json
import sys
from pathlib import Path

out, cache, app, epochs, batch, device, floor = sys.argv[1:]
root = Path(out)
source = json.loads((Path(cache) / 'metadata.json').read_text())
target = json.loads((root / 'teacher/cache/metadata.json').read_text())
if (source['app'] != app.upper() or source['split_policy'] != 'run-temporal'
        or source['source_windows'] != target['source_windows']):
    sys.exit('Resume requires matching run-temporal caches for the selected app')
if (root / 'comparison.csv').exists() or (root / 'modify/results/evaluation.json').exists():
    sys.exit('Resume is for runs interrupted during MODIFy training')
for model in ('teacher', 'eadro'):
    run = root / model
    report = json.loads((run / 'results/evaluation.json').read_text())
    history = json.loads((run / 'model/history.json').read_text())
    if (report['source_windows'] != source['source_windows'] or len(history) != int(epochs)
            or report['batch_size'] != int(batch) or (device != 'auto' and report['device'] != device)):
        sys.exit(f'Existing {model} result differs from resume settings')
if json.loads((root / 'teacher/results/evaluation.json').read_text())['min_validation_f1'] != float(floor):
    sys.exit('Resume MIN_VALIDATION_F1 differs from the Teacher result')
PYRESUME
  modify_run="$(mktemp -d "$out/modify-retry.XXXXXX")"
elif [[ -z "${EADRO_CACHE_DIR:-}" ]]; then
  time "$PYTHON_BIN" -m eadro.cli preprocess --config "$config" --cache "$baseline_cache" \
    --split-policy run-temporal --test-ratio .3 --limit-per-group "${LIMIT_PER_GROUP:-0}" \
    --max-templates "${MAX_TEMPLATES:-32}" --hawkes-backend "${HAWKES_BACKEND:-scipy}" \
    ${raw_args[@]+"${raw_args[@]}"}
else
  "$PYTHON_BIN" - "$baseline_cache" "$app" "${LIMIT_PER_GROUP:-0}" <<'PY'
import json
import sys
from pathlib import Path

cache, app, limit = sys.argv[1:]
meta = json.loads((Path(cache) / 'metadata.json').read_text())
if (meta.get('app') != app.upper() or meta.get('split_policy') != 'run-temporal'
        or meta.get('requested_test_ratio') != .3
        or meta.get('smoke_limit_per_group') != int(limit)):
    sys.exit('EADRO_CACHE_DIR must match the app, run-temporal 70/30 split and window limit.')
PY
fi

if [[ -z "${RESUME_DIR:-}" ]]; then
  time "$PYTHON_BIN" -m teacher.cli preprocess --config "$config" --cache "$teacher_cache" \
  --protocol eadro --eadro-window-cache "$baseline_cache" --log-features "${LOG_FEATURES:-levels}" \
  --kpi-normalization "${KPI_NORMALIZATION:-service-zscore}" ${raw_args[@]+"${raw_args[@]}"}
  time "$PYTHON_BIN" -m teacher.validate "$teacher_cache"
fi

settings=(--device "$DEVICE" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE"
          --min-validation-f1 "$MIN_VALIDATION_F1")
TIMEFORMAT='%3R'
for model in teacher eadro modify; do
  run="$out/$model"
  if [[ "$model" == modify ]]; then
    run="$modify_run"
  elif [[ -n "${RESUME_DIR:-}" ]]; then
    continue
  fi
  mkdir -p "$run"
  cache="$baseline_cache"
  model_args=(--seed 42)
  if [[ "$model" == modify ]]; then model_args+=(--lr "${MODIFY_LR:-0.001}"); fi
  if [[ "$model" == teacher ]]; then
    cache="$teacher_cache"
    model_args=(--config "$config" --context-localization --temporal-encoder gru --graph-encoder gatv2)
    if [[ "$app" == tt && "${STATIC_TOPOLOGY:-1}" == 1 ]]; then model_args+=(--static-topology); fi
  fi
  { time "$PYTHON_BIN" -m "$model.cli" train --cache "$cache" --output "$run/model" \
    "${settings[@]}" "${model_args[@]}" 2>&1 | tee "$run/train.log"; } 2>"$run/train.seconds"
  { time "$PYTHON_BIN" -m "$model.cli" evaluate --cache "$cache" \
    --checkpoint "$run/model/best.pt" --output "$run/results" --device "$DEVICE" \
    --batch-size "$BATCH_SIZE" 2>&1 | tee "$run/test.log"; } 2>"$run/test.seconds"
done

CACHE_DIR="$teacher_cache" TEACHER_CHECKPOINT="$out/teacher/model/best.pt" \
  STUDENT_OUTPUT_DIR="$out/students" NODE_CACHE_DIR= bash scripts/compare_students.sh

"$PYTHON_BIN" - "$out" "$modify_run" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
models = {'teacher': 'teacher', 'eadro': 'eadro', 'modify': 'modify',
          'student-supervised': 'students/supervised', 'student-distilled': 'students/lcr'}
fields = ('windows', 'positive', 'localization_denominator', 'independent_events',
          'precision', 'recall', 'f1', 'pr_auc_ap', 'event_recall', 'top1', 'top3', 'top5', 'mrr',
          'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr', 'parameters',
          'forward_seconds', 'source_windows', 'smoke_limit_per_group')
rows = []
for model, folder in models.items():
    run = Path(sys.argv[2]) if model == 'modify' else root / folder
    report = json.loads((run / 'results/evaluation.json').read_text())
    epoch = report['epoch'] if 'epoch' in report else report['checkpoint_epoch'] + 1
    rows.append(dict(model=model, student_mode=Path(folder).name if model.startswith('student-') else '',
                     selected_epoch=epoch,
                     train_seconds=float((run / 'train.seconds').read_text().splitlines()[-1]),
                     test_seconds=float((run / 'test.seconds').read_text().splitlines()[-1]),
                     **{key: report[key] for key in fields}))
for key in ('source_windows', 'windows', 'positive', 'localization_denominator',
            'independent_events', 'smoke_limit_per_group'):
    if not rows[0]['source_windows'] or len({row[key] for row in rows}) != 1:
        sys.exit(f'Test report mismatch: {key}')
with (root / 'comparison.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Comparison table: {root / "comparison.csv"}')
PY
