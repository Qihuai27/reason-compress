#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" -m pntd.train.sft_tool \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-jsonl data/processed/hotpotqa_5k/tool_sft.jsonl \
  --output-dir runs/tool_qwen3_4b_lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --max-steps 1000 \
  --bf16 \
  "${@}"

"$PYTHON_BIN" -m pntd.train.sft_controller \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-jsonl data/processed/hotpotqa_5k/controller_sft.jsonl \
  --output-dir runs/controller_qwen3_4b_lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --max-steps 1000 \
  --bf16 \
  "${@}"
