#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
device="${DEVICE:-cpu}"
if [[ $# -eq 0 ]]; then
  set -- tt sn
fi
for app in "$@"; do
  case "$app" in
    tt|sn) ;;
    *) printf 'Usage: %s [tt|sn] ...\n' "$0" >&2; exit 2 ;;
  esac
done
"$python_bin" -m pytest -q
mkdir -p artifacts
work_dir="$(mktemp -d artifacts/smoke.XXXXXX)"
printf 'Smoke test outputs in %s\n' "$work_dir"
for app in "$@"; do
  cache="$work_dir/$app-cache"
  output="$work_dir/$app-model"
  "$python_bin" -m teacher.cli preprocess --config "configs/${app}.json" --cache "$cache" --limit-per-group 3
  "$python_bin" -m teacher.validate "$cache"
  "$python_bin" -m teacher.cli train --config "configs/${app}.json" --cache "$cache" --output "$output" --epochs 1 --device "$device"
  "$python_bin" -m teacher.cli evaluate --cache "$cache" --checkpoint "$output/best.pt" --output "$work_dir/$app-results" --device "$device"
done
