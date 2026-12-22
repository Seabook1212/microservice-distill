#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="${1:-}"
case "$app" in
  tt|sn) ;;
  *) echo "Usage: bash $0 tt|sn" >&2; exit 2 ;;
esac
export PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}" DEVICE="${DEVICE:-auto}"
export EPOCHS="${EPOCHS:-20}" BATCH_SIZE="${BATCH_SIZE:-16}"
export MIN_VALIDATION_F1="${MIN_VALIDATION_F1:-0.995}"
limit="${LIMIT_PER_GROUP:-0}"
ratio="${EVENT_RATIO:-1:1:1}"
case "$ratio" in
  1:1:1) max_fold=3 ;;
  7:1:2) max_fold=5 ;;
  *) echo "EVENT_RATIO must be 1:1:1 or 7:1:2" >&2; exit 2 ;;
esac
read -r -a folds <<< "${FOLDS:-1}"
if ! [[ "$EPOCHS" =~ ^[0-9]+$ && "$EPOCHS" -ge 2 ]]; then
  echo "Use EPOCHS >= 2 for OrEdge reconstruction warmup" >&2; exit 2
fi
if [[ -n "${PREPARED_DIR:-}" && "${#folds[@]}" != 1 ]]; then
  echo "PREPARED_DIR can supply exactly one fold" >&2; exit 2
fi
seen=""
for fold in "${folds[@]}"; do
  if ! [[ "$fold" =~ ^[1-5]$ && "$fold" -le "$max_fold" && "$seen" != *"$fold"* ]]; then
    echo "FOLDS must contain distinct fold numbers from 1 to $max_fold" >&2; exit 2
  fi
  seen="$seen$fold"
done
[[ -n "$seen" ]] || exit 2
config="configs/$app.json"
raw=()
if [[ -n "${DATA_ROOT:-}" ]]; then raw+=(--data-root "$DATA_ROOT"); fi
mkdir -p artifacts
out="$(mktemp -d "artifacts/$app-fault-event.XXXXXX")"
printf 'Fault-event comparison outputs in %s\n' "$out"
printf 'Train/validation/test event ratio %s, folds %s\n' "$ratio" "${folds[*]}"
TIMEFORMAT='%3R'
for fold in "${folds[@]}"; do
  root="$out/fold-$fold"
  mkdir "$root"
  prepared="${PREPARED_DIR:-$root}"
  cache="$prepared/cache"
  modalities="$prepared/modalities"
  graphs="$prepared/graphs"
  if [[ -z "${PREPARED_DIR:-}" ]]; then
    "$PYTHON_BIN" -m teacher.cli preprocess --config "$config" --cache "$cache" \
      --protocol eadro --split-policy fault-event --event-ratio "$ratio" --event-fold "$fold" --limit-per-group "$limit" \
      --log-features levels --kpi-normalization service-zscore ${raw[@]+"${raw[@]}"} 2>&1 | tee "$root/teacher-prep.log"
    "$PYTHON_BIN" -m eadro.cli preprocess --config "$config" --cache "$modalities" \
      --window-cache "$cache" ${raw[@]+"${raw[@]}"} 2>&1 | tee "$root/eadro-prep.log"
    "$PYTHON_BIN" -m art.cli prepare --cache "$cache" --output "$graphs" \
      ${raw[@]+"${raw[@]}"} 2>&1 | tee "$root/graphs.log"
  fi
  "$PYTHON_BIN" -m teacher.validate "$cache" | tee "$root/validation.json"
  "$PYTHON_BIN" -m scripts.fault_event_report check "$root" "$prepared" "$app" "$fold" "$limit" "$ratio"
  for model in teacher eadro modify art star oredge; do
    run="$root/$model"
    mkdir "$run"
    input="$modalities"
    fit=(--min-validation-f1 "$MIN_VALIDATION_F1")
    extra=()
    case "$model" in
      teacher)
        input="$cache"
        fit+=(--config "$config" --context-localization --temporal-encoder gru --graph-encoder gatv2)
        if [[ "$app" == tt ]]; then fit+=(--static-topology); fi ;;
      art|star)
        input="$cache"
        extra=(--graphs "$graphs")
        fit=(--graphs "$graphs" --threshold-policy validation-f1)
        if [[ "$model" == star ]]; then fit+=(--config configs/star.json); fi ;;
      oredge) fit=(--config configs/oredge.json --trace-mode latency-zero) ;;
    esac
    printf '\nFold %s, training %s\n' "$fold" "$model"
    common=(--cache "$input" --device "$DEVICE" --batch-size "$BATCH_SIZE")
    { time "$PYTHON_BIN" -m "$model.cli" train "${common[@]}" --output "$run/model" \
      --seed 42 --epochs "$EPOCHS" "${fit[@]}" 2>&1 | tee "$run/train.log"; } 2>"$run/train.seconds"
    { time "$PYTHON_BIN" -m "$model.cli" evaluate "${common[@]}" --checkpoint "$run/model/best.pt" \
      --output "$run/results" ${extra[@]+"${extra[@]}"} 2>&1 | tee "$run/test.log"; } 2>"$run/test.seconds"
    if [[ "$model" == teacher ]]; then
      CACHE_DIR="$cache" TEACHER_CHECKPOINT="$run/model/best.pt" STUDENT_OUTPUT_DIR="$root/students" \
        NODE_CACHE_DIR= INFLUENCE=off INFLUENCE_STRENGTH= bash scripts/compare_students.sh
    fi
  done
  "$PYTHON_BIN" -m scripts.fault_event_report collect "$root" "$prepared" "$app" "$fold" "$limit" "$ratio"
done
"$PYTHON_BIN" -m scripts.fault_event_report summary "$out"
