# Protocolized Neural Tool Distillation for HotpotQA

## Goal

This repository is a minimal, reproducible scaffold for protocolized model-tool distillation on HotpotQA distractor. It compares a normal reader/controller path against a protocol controller that can call one typed model-backed tool, `PACK_EVIDENCE`.

The local code path is intentionally CPU-friendly: tests, tiny data building, oracle ablations, and smoke evaluation do not download LLM weights.

## Algorithmic Idea

The controller never sees raw paragraph text in protocol mode. It sees only the question, paragraph titles, compact support atoms, belief slots, read titles, and the current step. It can call `PACK_EVIDENCE` on one or two titles. The tool receives selected raw paragraphs and returns bounded evidence atoms that are schema-validated before entering controller state.

This separation lets experiments measure:

- controller selection quality;
- tool evidence-extraction quality;
- final answer quality;
- token, call, and paragraph cost.

## Base Models

Default single-GPU experiment:

```yaml
controller_base_model: Qwen/Qwen3-4B-Instruct-2507
tool_base_model: Qwen/Qwen3-4B-Instruct-2507
```

Larger frozen-tool variant:

```yaml
controller_base_model: Qwen/Qwen3-4B-Instruct-2507
tool_base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
```

Strict base-model ablation:

```yaml
controller_base_model: Qwen/Qwen3-4B-Base
tool_base_model: Qwen/Qwen3-4B-Base
```

## Installation

Fast local setup with `uv`:

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dev]'
```

Optional model-training packages:

```bash
uv pip install -e '.[dev,model]'
```

Recommended Hugging Face cache placement before downloading models on a GPU machine:

```bash
export HF_HOME=/Volumes/fast_cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"
```

Optional one-shot prefetch commands for a configured GPU or large-cache machine:

```bash
uv pip install 'huggingface_hub[hf_transfer]'
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir-use-symlinks auto
huggingface-cli download hotpotqa/hotpot_qa --repo-type dataset --local-dir-use-symlinks auto
```

## Data

The loader supports:

- local JSON files in the original HotpotQA format;
- Hugging Face `hotpotqa/hotpot_qa`, config `distractor`, when the optional `datasets` package and network/cache are available.

The offline fixture lives at `tests/fixtures/hotpot_tiny.json`.

## Tool Protocol

`PACK_EVIDENCE` accepts selected paragraphs plus current belief state and returns:

- `status`: `ok` or `insufficient`;
- `support`: bounded support atoms with copied spans;
- `missing`: missing slot hints.

The validator rejects hidden reasoning fields, final answers, unsupported spans, invalid sentence ids, unknown top-level keys, and over-budget support.

## Smoke Test

```bash
bash scripts/run_smoke.sh
pytest -q
```

The smoke path loads the tiny fixture, builds supervision JSONL, runs oracle/heuristic evaluations, and runs unit tests without GPU or network access.

## Build Supervision

Tiny fixture:

```bash
python -m pntd.data.build_supervision \
  --local-json tests/fixtures/hotpot_tiny.json \
  --split train \
  --out-dir runs/smoke/supervision
```

HotpotQA cached/downloaded dataset:

```bash
python -m pntd.data.build_supervision \
  --dataset hotpotqa/hotpot_qa \
  --config distractor \
  --split train \
  --max-examples 5000 \
  --out-dir data/processed/hotpotqa_5k
```

## Train Tool LoRA

```bash
python -m pntd.train.sft_tool \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-jsonl data/processed/hotpotqa_5k/tool_sft.jsonl \
  --output-dir runs/tool_qwen3_4b_lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --max-steps 1000 \
  --bf16
```

Use `--dry-run` on a Mac to validate arguments without loading models.

## Train Controller LoRA

```bash
python -m pntd.train.sft_controller \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-jsonl data/processed/hotpotqa_5k/controller_sft.jsonl \
  --output-dir runs/controller_qwen3_4b_lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --max-steps 1000 \
  --bf16
```

## Frozen-Tool GRPO Evaluation

```bash
python -m pntd.rl.frozen_tool_grpo \
  --controller runs/controller_qwen3_4b_lora \
  --tool runs/tool_qwen3_4b_lora \
  --tool-mode frozen \
  --split validation \
  --max-examples 1000 \
  --group-size 4 \
  --output-dir runs/frozen_grpo \
  --dry-run
```

## Alternating Tool Adaptation

```bash
python -m pntd.rl.alternating_tool_adapt \
  --controller runs/controller_qwen3_4b_lora \
  --tool runs/tool_qwen3_4b_lora \
  --split train \
  --max-examples 1000 \
  --outer-iters 3 \
  --controller-steps 200 \
  --tool-steps 200 \
  --output-dir runs/alternating \
  --dry-run
```

## Oracle Ablations

```bash
bash scripts/eval_oracle_ablations.sh
```

This writes grouped metrics under `runs/oracle_ablations`.

## Metrics

Evaluation reports answer EM/F1, support EM/F1, joint EM/F1, scalar reward, tool calls, paragraphs read, tool/controller token estimates, invalid rate, average steps, compression proxy, wall-clock time, and simple selection/tool decomposition metrics.

## Expected First-Pass Results

- protocol frozen should reduce paragraph/token cost relative to ReAct-read at comparable support F1 if the protocol is adequate;
- unfrozen may improve in-domain support extraction but may not improve OOD/generalized splits;
- oracle-selector/learned-tool and learned-selector/oracle-tool identify whether the bottleneck is the model-tool or controller.

## Limitations

- LLM wrappers are interfaces with optional dependency checks; tests use oracle and heuristic backends.
- GRPO and alternating adaptation are dry-run scaffolds on Mac and need real model-policy integration on a GPU machine.
- The local evaluator is compatible with HotpotQA-style EM/F1 semantics but is not a byte-for-byte wrapper around the official script.
- Tiny fixture metrics are correctness checks, not research results.
