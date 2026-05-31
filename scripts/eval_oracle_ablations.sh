#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" -m pntd.eval.oracle_ablations \
  --config configs/smoke.yaml \
  --split validation \
  --max-examples 2 \
  --out runs/oracle_ablations
