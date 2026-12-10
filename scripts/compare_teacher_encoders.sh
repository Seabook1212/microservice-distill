#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

app="${1:-tt}"
case "$app" in
  tt|sn) ;;
  *) printf 'Usage: %s [tt|sn]\n' "$0" >&2; exit 2 ;;
esac
: "${CACHE_DIR:?Set CACHE_DIR to an existing Teacher window cache}"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-auto}"
config="configs/$app.json"
topology_default=0
if [[ "$app" == tt ]]; then topology_default=1; fi
train_args=()
if [[ "${STATIC_TOPOLOGY:-$topology_default}" == 1 ]]; then train_args+=(--static-topology); fi
if [[ "${CONTEXT_LOCALIZATION:-1}" == 1 ]]; then train_args+=(--context-localization); fi
if [[ -n "${MIN_VALIDATION_F1:-}" ]]; then train_args+=(--min-validation-f1 "$MIN_VALIDATION_F1"); fi
if [[ -n "${EPOCHS:-}" ]]; then train_args+=(--epochs "$EPOCHS"); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then train_args+=(--batch-size "$BATCH_SIZE"); fi

mkdir -p artifacts
work_dir="$(mktemp -d "artifacts/$app-teacher-encoders.XXXXXX")"
printf 'Teacher comparison outputs in %s\n' "$work_dir"

"$python_bin" - "$CACHE_DIR" "$config" "$work_dir" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

cache, config_path, output = map(Path, sys.argv[1:])
config = json.loads(config_path.read_text())
metadata = json.loads((cache / 'metadata.json').read_text())
if metadata['config']['app'] != config['app']:
    sys.exit('Cache application does not match the comparison configuration')
identity = dict(cache=str(cache.resolve()),
                manifest_sha256=hashlib.sha256((cache / 'manifest.json').read_bytes()).hexdigest())
(output / 'cache.json').write_text(json.dumps(identity, indent=2) + '\n')
PY
"$python_bin" -m teacher.validate "$CACHE_DIR" | tee "$work_dir/cache-validation.json"

pairs=(gru:gatv2 mambasl:gatv2 transformer:gatv2 gru:gdt gru:dune gru:dsnn)
for pair in "${pairs[@]}"; do
  temporal="${pair%:*}"
  graph="${pair#*:}"
  out="$work_dir/$temporal-$graph"
  mkdir -p "$out"
  printf '\nTraining and testing %s + %s\n' "$temporal" "$graph"
  "$python_bin" -m teacher.cli train --config "$config" --cache "$CACHE_DIR" \
    --output "$out/model" --device "$device" --temporal-encoder "$temporal" \
    --graph-encoder "$graph" "${train_args[@]}" 2>&1 | tee "$out/train.log"
  "$python_bin" -m teacher.cli evaluate --cache "$CACHE_DIR" --checkpoint "$out/model/best.pt" \
    --output "$out/results" --device "$device" 2>&1 | tee "$out/test.log"
done

"$python_bin" - "$work_dir" "${pairs[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
fields = (
    'windows', 'positive', 'localization_denominator', 'f1', 'precision', 'recall', 'pr_auc_ap',
    'event_recall', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr', 'parameters',
    'test_seconds', 'forward_seconds', 'peak_cuda_bytes', 'batch_size', 'device', 'seed',
    'protocol', 'static_topology', 'context_localization', 'min_validation_f1',
)
rows = []
for pair in sys.argv[2:]:
    temporal, graph = pair.split(':')
    run = root / f'{temporal}-{graph}'
    training = json.loads((run / 'model/training.json').read_text())
    test = json.loads((run / 'results/evaluation.json').read_text())
    rows.append(dict(temporal_encoder=temporal, graph_encoder=graph,
                     epochs=training['epochs'], training_seconds=training['training_seconds'],
                     selected_epoch=test['checkpoint_epoch'] + 1, **{key: test[key] for key in fields}))
with (root / 'comparison.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Comparison table: {root / "comparison.csv"}')
PY
