#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" -m pntd.data.build_supervision \
  --local-json tests/fixtures/hotpot_tiny.json \
  --split train \
  --out-dir runs/smoke/supervision

"$PYTHON_BIN" -m pntd.eval.run_eval \
  --config configs/smoke.yaml \
  --controller oracle \
  --tool heuristic \
  --split validation \
  --max-examples 2 \
  --out runs/smoke/oracle_selector_heuristic_tool

"$PYTHON_BIN" -m pntd.eval.run_eval \
  --config configs/smoke.yaml \
  --controller heuristic \
  --tool oracle \
  --split validation \
  --max-examples 2 \
  --out runs/smoke/heuristic_selector_oracle_tool

if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  "$PYTHON_BIN" -m pytest -q
else
  "$PYTHON_BIN" tests/run_no_pytest.py
fi
