#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" -m pntd.data.build_supervision \
  --dataset hotpotqa/hotpot_qa \
  --config distractor \
  --split train \
  --max-examples 5000 \
  --out-dir data/processed/hotpotqa_5k
