#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Pass a completed compare_edge_gru.sh run, or supply both paths explicitly.
run="${1:-}"
if [[ -z "$run" && ( -z "${CACHE_DIR:-}" || -z "${TEACHER_CHECKPOINT:-}" ) ]]; then
  echo "Usage: bash $0 <edge-gru-comparison-directory>   (or set CACHE_DIR and TEACHER_CHECKPOINT)" >&2
  exit 2
fi
variant="${TEACHER_VARIANT:-edge-gru}"
cache="${CACHE_DIR:-$run/cache}"
checkpoint="${TEACHER_CHECKPOINT:-$run/$variant/model/best.pt}"
if [[ ! -f "$cache/metadata.json" || ! -f "$checkpoint" ]]; then
  printf 'Expected Teacher cache %s and checkpoint %s. Override CACHE_DIR or TEACHER_CHECKPOINT if needed.\n' "$cache" "$checkpoint" >&2
  exit 2
fi
mkdir -p artifacts
out="$(mktemp -d artifacts/temporal-kd.XXXXXX)"
printf 'Temporal comparison outputs in %s/results\n' "$out"
read -r -a steps <<< "${TEMPORAL_STEPS:-3 6 10}"
read -r -a seeds <<< "${SEEDS:-42}"
args=(--cache "$cache" --teacher-checkpoint "$checkpoint" --output "$out/results"
      --plan temporal --test-finalists --device "${DEVICE:-auto}" --epochs "${EPOCHS:-20}"
      --min-validation-f1 "${MIN_VALIDATION_F1:-0.995}" --batch-size "${BATCH_SIZE:-16}"
      --temporal-steps "${steps[@]}" --seeds "${seeds[@]}" --lambda-temporal "${LAMBDA_TEMPORAL:-0.1}")
if [[ -n "${NODE_CACHE_DIR:-}" ]]; then args+=(--nodes "$NODE_CACHE_DIR"); fi
if [[ -n "${TEMPORAL_CACHE:-}" ]]; then args+=(--temporal-cache "$TEMPORAL_CACHE"); fi
if [[ -n "${DATA_ROOT:-}" ]]; then args+=(--data-root "$DATA_ROOT"); fi
"${PYTHON_BIN:-.venv/bin/python}" -m student.ablation "${args[@]}" 2>&1 | tee "$out/comparison.log"
printf 'Validation ranking: %s/results/summary.csv\nTest results: %s/results/test.csv\n' "$out" "$out"
