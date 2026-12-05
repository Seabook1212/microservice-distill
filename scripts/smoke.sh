#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pytest -q
for app in tt sn; do
  cache="artifacts/${app}-smoke"
  output="artifacts/${app}-smoke-model"
  .venv/bin/python -m teacher.cli preprocess --config "configs/${app}.json" --cache "$cache" --limit-per-group 3
  .venv/bin/python -m teacher.validate "$cache"
  .venv/bin/python -m teacher.cli train --config "configs/${app}.json" --cache "$cache" --output "$output" --epochs 1 --device cpu
  .venv/bin/python -m teacher.cli evaluate --cache "$cache" --checkpoint "$output/best.pt" --output "artifacts/${app}-smoke-results" --device cpu
done
