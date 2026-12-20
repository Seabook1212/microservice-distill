#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-}"
case "$app" in
  tt|sn|re2ob) ;;
  *) printf 'Usage: %s tt|sn|re2ob\n' "$0" >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-.venv/bin/python}"
config="configs/$app.json"
device="${DEVICE:-auto}"
hidden="${EDGE_GRU_HIDDEN:-16}"
if ! [[ "$hidden" =~ ^[1-9][0-9]*$ ]]; then
  echo 'EDGE_GRU_HIDDEN must be positive for the paired comparison' >&2
  exit 2
fi

mkdir -p artifacts
out="$(mktemp -d "artifacts/$app-edge-gru.XXXXXX")"
cache="${CACHE_DIR:-$out/cache}"
printf 'Edge GRU comparison outputs in %s\n' "$out"
if [[ -z "${CACHE_DIR:-}" ]]; then
  prep=(--edge-sequences --limit-per-group "${LIMIT_PER_GROUP:-0}"
        --log-features levels --kpi-normalization service-zscore)
  if [[ -n "${DATA_ROOT:-}" ]]; then prep+=(--data-root "$DATA_ROOT"); fi
  if [[ "$app" == re2ob ]]; then
    prep+=(--re2ob-smoke-groups "${RE2OB_SMOKE_GROUPS:-0}")
  else
    prep+=(--protocol eadro --split-policy upstream-random)
  fi
  "$python_bin" -m teacher.cli preprocess --config "$config" --cache "$cache" \
    "${prep[@]}" 2>&1 | tee "$out/preprocess.log"
fi
"$python_bin" - "$cache" "$app" <<'PY'
import json
import sys
from pathlib import Path
from teacher.edge_gru import EDGE_SEQUENCE_FEATURES

cache, app = sys.argv[1:]
meta = json.loads((Path(cache) / 'metadata.json').read_text())
if meta['config']['app'] != app.upper():
    sys.exit('CACHE_DIR belongs to a different application')
if meta.get('edge_sequence_features') != EDGE_SEQUENCE_FEATURES:
    sys.exit('CACHE_DIR lacks Edge GRU sequences. Unset CACHE_DIR to build a fresh cache.')
print('Cache:', Path(cache).resolve(), 'Split:', meta['config'].get('split_strategy'),
      'Smoke limit:', meta['smoke_limit_per_group'])
PY
"$python_bin" -m teacher.validate "$cache" | tee "$out/cache-validation.json"

train=(--config "$config" --cache "$cache" --device "$device" --temporal-encoder gru
       --graph-encoder gatv2 --context-localization --min-validation-f1 "${MIN_VALIDATION_F1:-0.995}"
       --epochs "${EPOCHS:-20}" --batch-size "${BATCH_SIZE:-16}" --seed "${SEED:-42}")
if [[ "$app" == tt ]]; then train+=(--static-topology); fi
for variant in baseline edge-gru; do
  width=0
  if [[ "$variant" == edge-gru ]]; then width="$hidden"; fi
  run="$out/$variant"
  mkdir -p "$run"
  printf '\nTraining %s (edge_gru_hidden=%s)\n' "$variant" "$width"
  "$python_bin" -m teacher.cli train "${train[@]}" --edge-gru-hidden "$width" \
    --output "$run/model" 2>&1 | tee "$run/train.log"
  "$python_bin" -m teacher.cli evaluate --cache "$cache" --device "$device" \
    --checkpoint "$run/model/best.pt" --output "$run/results" 2>&1 | tee "$run/test.log"
done

"$python_bin" - "$out" "$cache" <<'PY'
import csv
import json
import sys
from pathlib import Path

out, cache = map(Path, sys.argv[1:])
shared = ('source_windows', 'windows', 'positive', 'localization_denominator', 'batch_size',
          'device', 'seed', 'min_validation_f1', 'static_topology', 'context_localization')
fields = (*shared, 'split_strategy', 'smoke_limit_per_group', 'threshold', 'precision', 'recall',
          'f1', 'pr_auc_ap', 'event_recall', 'top1', 'top3', 'top5', 'mrr', 'gated_top1',
          'gated_top3', 'gated_top5', 'gated_mrr', 'parameters', 'test_seconds', 'forward_seconds',
          'peak_cuda_bytes', 'selected_validation_f1', 'selected_validation_gated_mrr')
rows = []
for variant in ('baseline', 'edge-gru'):
    run = out / variant
    train = json.loads((run / 'model/training.json').read_text())
    test = json.loads((run / 'results/evaluation.json').read_text())
    rows.append(dict(model=variant, edge_gru_hidden=test['model_config']['edge_gru_hidden'],
                     epochs=train['epochs'], selected_epoch=test['checkpoint_epoch'] + 1,
                     training_seconds=train['training_seconds'], cache=str(cache.resolve()),
                     **{k: test[k] for k in fields}))
if any(rows[0][k] != rows[1][k] for k in shared):
    sys.exit('Inconsistent data or settings across variants')
with (out / 'comparison.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row['model'], {k: row[k] for k in ('f1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr')})
print('Comparison:', out / 'comparison.csv')
PY
