# Codex Interaction File: Protocolized Neural Tool Distillation on HotpotQA

## 0. One-line objective

Implement a minimal, reproducible research codebase for **protocolized model-tool distillation** on **HotpotQA distractor**. The system should compare a ReAct-style baseline against a protocolized controller that calls a model-backed evidence-packing tool, under both frozen-tool and LoRA-adapted-tool settings.

This file is intended to be pasted directly into Codex as the implementation task.

---

## 1. Base-model choices

### 1.1 Codex model for implementation

Use the strongest available Codex implementation model:

```bash
codex -m gpt-5.5
```

For cheap parallel sub-tasks, use:

```bash
codex -m gpt-5.4-mini
```

Do not assume cloud tasks allow custom model selection. If the local Codex configuration already has a default model, do not overwrite it unless necessary.

### 1.2 Experimental LLM bases

Use these defaults in config files and README.

#### Default single-GPU experiment

Use the same open-weight instruction model for controller and model-tool:

```yaml
controller_base_model: Qwen/Qwen3-4B-Instruct-2507
tool_base_model: Qwen/Qwen3-4B-Instruct-2507
```

Rationale: this is the lowest-friction setup for proving the algorithmic claim. It keeps controller/tool capacity symmetric and allows frozen-vs-unfrozen comparison without confounding model-family differences.

#### Larger frozen-tool variant

For a stronger frozen model-tool while keeping the controller cheaper:

```yaml
controller_base_model: Qwen/Qwen3-4B-Instruct-2507
tool_base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
```

Only enable this variant behind a config flag; the default smoke tests must not require it.

#### Strict base-model variant

For a purer training-from-base ablation:

```yaml
controller_base_model: Qwen/Qwen3-4B-Base
tool_base_model: Qwen/Qwen3-4B-Base
```

This is not the default because the first validation target is pipeline correctness and cost/accuracy Pareto behavior, not base-model pretraining analysis.

---

## 2. Research hypothesis to encode in the repo

The implementation should test the following claim:

> A protocolized model-backed tool can compress ReAct-style natural-language trajectories into short, typed, validated macro-actions. Frozen tools mainly improve the controller's calling distribution. Unfrozen tools improve the tool kernel on the controller-induced distribution, but may over-specialize and should be evaluated with oracle ablations.

The codebase should explicitly separate:

1. controller selection quality;
2. tool evidence-extraction quality;
3. final answer quality;
4. token/call/paragraph cost.

---

## 3. Dataset

Use **HotpotQA distractor**.

Each example should be normalized internally to:

```python
@dataclass
class HotpotExample:
    id: str
    question: str
    answer: str
    context: list[Paragraph]
    supporting_facts: list[SupportFact]
    type: str | None
    level: str | None

@dataclass
class Paragraph:
    title: str
    sentences: list[str]

@dataclass(frozen=True)
class SupportFact:
    title: str
    sent_id: int
```

Support both data sources:

1. Hugging Face dataset name: `hotpotqa/hotpot_qa`, config `distractor`.
2. Local JSON files in the original HotpotQA format.

The loader must normalize both formats to `HotpotExample`.

The repo must include a tiny fixture dataset under `tests/fixtures/hotpot_tiny.json` with 2 handcrafted examples so tests do not require a network connection.

---

## 4. Tool protocol

Implement exactly one model-backed tool for the first version: `PACK_EVIDENCE`.

The controller never receives all paragraph text directly except through the tool observation. The controller receives only:

```python
ProtocolState(
    question: str,
    titles: list[str],
    belief_slots: list[BeliefSlot],
    support_atoms: list[SupportAtom],
    read_titles: set[str],
    step: int,
)
```

### 4.1 Controller actions

The controller action space is:

```python
class ActionType(str, Enum):
    PACK_EVIDENCE = "PACK_EVIDENCE"
    ANSWER = "ANSWER"
    ABORT = "ABORT"
```

`PACK_EVIDENCE` action:

```json
{
  "action": "PACK_EVIDENCE",
  "titles": ["Title A", "Title B"]
}
```

Constraints:

- `1 <= len(titles) <= 2`
- each title must be in the example context
- repeated titles are invalid
- default maximum protocol steps: `T_max = 3`

`ANSWER` action:

```json
{
  "action": "ANSWER",
  "answer": "string",
  "supporting_facts": [["title", 0], ["title", 1]]
}
```

`ABORT` action:

```json
{"action": "ABORT"}
```

### 4.2 PACK_EVIDENCE input schema

```json
{
  "tool": "PACK_EVIDENCE",
  "input": {
    "question": "string",
    "paragraphs": [
      {
        "title": "string",
        "sentences": [
          {"sent_id": 0, "text": "string"}
        ]
      }
    ],
    "current_belief": {
      "supporting_facts": [
        {"title": "string", "sent_id": 0}
      ],
      "slots": [
        {
          "name": "string",
          "value": "string|null",
          "source": {"title": "string", "sent_id": 0}
        }
      ]
    },
    "constraints": {
      "max_support": 2,
      "allow_final_answer": false
    }
  }
}
```

### 4.3 PACK_EVIDENCE output schema

```json
{
  "status": "ok|insufficient",
  "support": [
    {
      "title": "string",
      "sent_id": 0,
      "role": "bridge|constraint|left|right|answer_bearing",
      "span": "exact substring copied from the sentence",
      "slot": {
        "name": "string",
        "value": "string",
        "value_type": "entity|date|number|boolean|text"
      }
    }
  ],
  "missing": [
    {
      "slot_name": "string",
      "hint": "string"
    }
  ]
}
```

### 4.4 Validator rules

Implement `validate_pack_evidence_output(input_obj, output_obj) -> ValidationResult`.

Validation passes iff:

1. output parses as JSON;
2. `status in {"ok", "insufficient"}`;
3. every support title is one of the input paragraph titles;
4. every `sent_id` exists for its title;
5. every `span` is an exact substring of the referenced sentence;
6. `len(support) <= max_support`;
7. output does not contain `answer`, `final_answer`, `rationale`, `chain_of_thought`, or `thought` fields anywhere recursively;
8. `slot.value` must be a substring of the referenced sentence unless `value_type == "boolean"`;
9. if `status == "insufficient"`, `support` may be empty; if `status == "ok"`, `support` must be non-empty;
10. unknown top-level keys are invalid.

The validator must be deterministic and covered by unit tests.

---

## 5. Protocol environment

Implement a small deterministic environment:

```python
class ProtocolEnv:
    def __init__(self, example: HotpotExample, tool: EvidenceTool, cfg: EnvConfig): ...
    def reset(self) -> ProtocolState: ...
    def step(self, action: ControllerAction) -> tuple[ProtocolState, Observation, float, bool, dict]: ...
```

State update rules:

- On valid `PACK_EVIDENCE`, call the tool on selected paragraphs.
- If tool output validates, append returned support atoms to `state.support_atoms`, append slot values to `state.belief_slots`, and mark selected titles as read.
- If tool output is invalid, increment invalid counter and return invalid observation.
- On `ANSWER`, terminate and compute reward.
- On `ABORT`, terminate with low reward.
- On `T_max` reached, force termination and compute reward using current predicted answer if present, otherwise zero answer score.

Do not let the controller see raw paragraph text. Raw paragraph text is available only inside `PACK_EVIDENCE` input.

---

## 6. Reward

Implement both scalar reward and decomposed metrics.

Default scalar reward:

```python
R = (
    ans_f1
    + cfg.eta_support * support_f1
    - cfg.lambda_paragraph * n_paragraph_read
    - cfg.lambda_call * n_tool_call
    - cfg.lambda_tool_token * (n_tool_tokens / 1000.0)
    - cfg.lambda_controller_token * (n_controller_tokens / 1000.0)
    - cfg.lambda_invalid * n_invalid
)
```

Default weights:

```yaml
eta_support: 0.5
lambda_paragraph: 0.02
lambda_call: 0.01
lambda_tool_token: 0.002
lambda_controller_token: 0.002
lambda_invalid: 1.0
```

Also compute official-style metrics:

- Answer EM
- Answer F1
- Supporting-fact EM
- Supporting-fact F1
- Joint EM
- Joint F1

If possible, include a wrapper to call the official `hotpot_evaluate_v1.py` script when available. Otherwise implement a local compatible evaluator and test it on fixtures.

---

## 7. Supervision construction

Do not require a teacher LLM for the first pass. Use gold supporting facts.

### 7.1 Tool SFT data

For each HotpotQA train example:

- For every paragraph containing at least one gold support sentence, create a positive `PACK_EVIDENCE` example.
- For 2-3 non-support paragraphs, create negative examples with:

```json
{"status": "insufficient", "support": [], "missing": []}
```

Output JSONL fields:

```json
{
  "id": "example_id::tool::0",
  "messages": [
    {"role": "system", "content": "You are PACK_EVIDENCE. Output only valid JSON matching the schema. Do not answer the question."},
    {"role": "user", "content": "<serialized PACK_EVIDENCE input>"},
    {"role": "assistant", "content": "<serialized PACK_EVIDENCE output>"}
  ],
  "metadata": {
    "source_id": "example_id",
    "label": "positive|negative",
    "titles": ["..."]
  }
}
```

### 7.2 Controller SFT data

Construct oracle protocol trajectories from gold support facts.

For each example:

1. state starts with question and all titles;
2. controller calls `PACK_EVIDENCE` on support title(s);
3. tool observation is oracle output derived from gold support sentences;
4. controller emits final `ANSWER` with gold answer and gold supporting facts.

For comparison questions, pack two support titles together when possible. For bridge questions, pack support titles in the gold-support order if available; otherwise alphabetical stable order.

Output JSONL fields:

```json
{
  "id": "example_id::controller::0",
  "messages": [
    {"role": "system", "content": "You are a protocol controller. Output only one JSON action."},
    {"role": "user", "content": "<serialized ProtocolState>"},
    {"role": "assistant", "content": "<serialized ControllerAction>"}
  ],
  "metadata": {
    "source_id": "example_id",
    "step": 0,
    "split": "train"
  }
}
```

---

## 8. Model wrappers

Implement three tool backends:

```python
class EvidenceTool(Protocol):
    def __call__(self, input_obj: PackEvidenceInput) -> PackEvidenceOutput: ...
```

1. `OracleEvidenceTool`: returns gold support atoms when selected paragraphs contain gold support facts.
2. `HeuristicEvidenceTool`: lexical baseline that selects sentences by question-token overlap.
3. `LLMEvidenceTool`: calls a local Hugging Face/vLLM model and validates/parses output.

Implement two controller backends:

1. `OracleController`: selects gold titles and answers with gold answer.
2. `LLMController`: calls a local HF/vLLM model and parses one JSON action.

For smoke tests, use oracle and heuristic backends. Do not require GPU models for CI.

---

## 9. Training scripts

Implement scripts with dry-run mode and tiny-data mode.

### 9.1 Build SFT datasets

```bash
python -m pntd.data.build_supervision \
  --dataset hotpotqa/hotpot_qa \
  --config distractor \
  --split train \
  --max-examples 5000 \
  --out-dir data/processed/hotpotqa_5k
```

Outputs:

```text
data/processed/hotpotqa_5k/tool_sft.jsonl
data/processed/hotpotqa_5k/controller_sft.jsonl
data/processed/hotpotqa_5k/metadata.json
```

### 9.2 Tool SFT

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

The implementation may use `transformers`, `peft`, `accelerate`, and optionally `trl`. If a package is unavailable, provide a clear error with install instructions. Do not make tests depend on these packages.

### 9.3 Controller SFT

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

### 9.4 Frozen-tool policy optimization

Implement a lightweight GRPO-style loop over sampled trajectories. If full model-policy updates are too heavy, implement the algorithm interface and a functional small-model/tiny-data path.

```bash
python -m pntd.rl.frozen_tool_grpo \
  --controller runs/controller_qwen3_4b_lora \
  --tool runs/tool_qwen3_4b_lora \
  --tool-mode frozen \
  --split validation \
  --max-examples 1000 \
  --group-size 4 \
  --output-dir runs/frozen_grpo
```

Use group baseline:

```python
A_j = R_j - mean(R_1, ..., R_M)
```

Objective:

```python
loss = -sum_j A_j * sum_t logprob_controller(action_jt | state_jt) + beta_kl * KL(controller || sft_controller)
```

### 9.5 Alternating tool adaptation

```bash
python -m pntd.rl.alternating_tool_adapt \
  --controller runs/controller_qwen3_4b_lora \
  --tool runs/tool_qwen3_4b_lora \
  --split train \
  --max-examples 1000 \
  --outer-iters 3 \
  --controller-steps 200 \
  --tool-steps 200 \
  --output-dir runs/alternating
```

Alternation:

1. freeze tool, update controller on trajectory reward;
2. collect on-policy tool calls;
3. freeze controller, adapt tool LoRA on local gold-derived labels for the actually selected paragraphs;
4. repeat.

Do not implement naive simultaneous joint RL as the default.

---

## 10. Evaluation and ablations

Implement a single evaluation command:

```bash
python -m pntd.eval.run_eval \
  --config configs/hotpotqa_protocol.yaml \
  --controller <controller_path_or_oracle_or_heuristic> \
  --tool <tool_path_or_oracle_or_heuristic> \
  --split validation \
  --max-examples 1000 \
  --out runs/eval/protocol_frozen.json
```

### Required experiment groups

| ID | Name | Controller | Tool | Purpose |
|---|---|---|---|---|
| A | full_context_direct | LLM direct QA | none | ordinary QA upper-ish baseline |
| B | react_read | LLM ReAct reader | none | natural-language trajectory baseline |
| C | protocol_frozen | LLM/SFT/RL controller | frozen `PACK_EVIDENCE` | test protocol compression and calling distribution |
| D | protocol_unfrozen | LLM/SFT/RL controller | LoRA-adapted `PACK_EVIDENCE` | test on-policy tool adaptation |
| E | oracle_selector_learned_tool | oracle controller | learned tool | estimate tool extraction ceiling |
| F | learned_selector_oracle_tool | learned controller | oracle tool | estimate controller selection ceiling |

For the first implementation pass, A and B may be minimal baselines; C-F must be implemented robustly.

### Required metrics

Task metrics:

```text
answer_em
answer_f1
support_em
support_f1
joint_em
joint_f1
```

System metrics:

```text
n_tool_calls
n_paragraph_read
n_tool_tokens
n_controller_tokens
invalid_rate
avg_steps
compression_vs_react_read
wall_clock_seconds_per_example
```

Selection/tool decomposition:

```text
support_title_recall
support_sentence_recall_given_title
oracle_selector_learned_tool_support_f1
learned_selector_oracle_tool_support_f1
```

Stratified metrics:

```text
by_type.bridge
by_type.comparison
by_level.easy
by_level.medium
by_level.hard
```

Do not feed `type` or `level` into the model. Use them only for reporting.

---

## 11. Repository structure to create

Create this structure:

```text
.
├── README.md
├── pyproject.toml
├── configs/
│   ├── hotpotqa_protocol.yaml
│   └── smoke.yaml
├── scripts/
│   ├── run_smoke.sh
│   ├── build_hotpotqa_supervision.sh
│   ├── eval_oracle_ablations.sh
│   └── train_minimal_lora.sh
├── src/
│   └── pntd/
│       ├── __init__.py
│       ├── data/
│       │   ├── hotpotqa.py
│       │   └── build_supervision.py
│       ├── protocol/
│       │   ├── schema.py
│       │   ├── validator.py
│       │   ├── state.py
│       │   └── prompts.py
│       ├── env/
│       │   └── protocol_env.py
│       ├── tools/
│       │   ├── base.py
│       │   ├── oracle.py
│       │   ├── heuristic.py
│       │   └── llm_tool.py
│       ├── controllers/
│       │   ├── oracle.py
│       │   ├── heuristic.py
│       │   └── llm_controller.py
│       ├── metrics/
│       │   ├── hotpot_metrics.py
│       │   └── cost.py
│       ├── train/
│       │   ├── sft_tool.py
│       │   └── sft_controller.py
│       ├── rl/
│       │   ├── frozen_tool_grpo.py
│       │   └── alternating_tool_adapt.py
│       └── eval/
│           ├── run_eval.py
│           └── oracle_ablations.py
└── tests/
    ├── fixtures/
    │   └── hotpot_tiny.json
    ├── test_hotpot_loader.py
    ├── test_pack_evidence_validator.py
    ├── test_env_step.py
    ├── test_metrics.py
    └── test_supervision_builder.py
```

Use package name `pntd` = Protocolized Neural Tool Distillation.

---

## 12. Implementation requirements

### 12.1 Strong typing

Use `pydantic` or dataclasses for schemas. Prefer Pydantic models for JSON validation. Make all parse/validate functions return structured error objects, not bare strings.

### 12.2 Determinism

Add seed control everywhere:

```yaml
seed: 13
```

Sampling must be reproducible when possible.

### 12.3 No hidden chain-of-thought leakage

Prompts and validators must forbid the model-tool from outputting hidden reasoning. The tool may output only evidence atoms, missing slots, and bounded spans copied from source sentences.

### 12.4 Smoke tests must pass without GPU

`bash scripts/run_smoke.sh` must run on CPU and must:

1. load `tests/fixtures/hotpot_tiny.json`;
2. build tool/controller supervision JSONL;
3. run oracle-selector + heuristic-tool eval;
4. run learned-selector + oracle-tool placeholder/heuristic eval;
5. run unit tests.

Expected smoke command:

```bash
pip install -e '.[dev]'
bash scripts/run_smoke.sh
pytest -q
```

### 12.5 Do not download large models in tests

Unit tests must not call Hugging Face model downloads. Put model-backed tests under an explicit marker:

```bash
pytest -m gpu
```

### 12.6 Output artifacts

Evaluation should write:

```text
runs/<name>/predictions.json
runs/<name>/metrics.json
runs/<name>/trajectories.jsonl
runs/<name>/costs.jsonl
```

Each trajectory JSONL row should include:

```json
{
  "id": "example_id",
  "question": "...",
  "actions": [...],
  "observations": [...],
  "answer_pred": "...",
  "support_pred": [["title", 0]],
  "answer_gold": "...",
  "support_gold": [["title", 0]],
  "metrics": {...},
  "cost": {...},
  "invalid_events": [...]
}
```

---

## 13. Prompt templates

### 13.1 System prompt for PACK_EVIDENCE

```text
You are PACK_EVIDENCE, a bounded evidence-compression tool.
You must output exactly one JSON object matching the required schema.
You must not answer the question.
You must not provide chain-of-thought, rationale, analysis, or free-form explanation.
Every support span must be copied exactly from one input sentence.
If the provided paragraphs do not contain useful evidence, output status="insufficient" with an empty support list.
```

### 13.2 User prompt for PACK_EVIDENCE

```text
Input JSON:
{pack_evidence_input_json}

Return only valid JSON with this schema:
{
  "status": "ok|insufficient",
  "support": [
    {
      "title": "string",
      "sent_id": 0,
      "role": "bridge|constraint|left|right|answer_bearing",
      "span": "exact substring copied from the sentence",
      "slot": {
        "name": "string",
        "value": "string",
        "value_type": "entity|date|number|boolean|text"
      }
    }
  ],
  "missing": [
    {"slot_name": "string", "hint": "string"}
  ]
}
```

### 13.3 System prompt for controller

```text
You are a protocol controller for HotpotQA.
You can only output one JSON action.
You do not see raw paragraph text; you only see titles, compact evidence atoms, and belief slots.
Use PACK_EVIDENCE to inspect at most two paragraph titles at a time.
Answer only when the collected evidence is sufficient.
Do not output free-form reasoning.
```

### 13.4 User prompt for controller

```text
Protocol state:
{protocol_state_json}

Allowed actions:
1. {"action":"PACK_EVIDENCE","titles":["Title A"]}
2. {"action":"PACK_EVIDENCE","titles":["Title A","Title B"]}
3. {"action":"ANSWER","answer":"string","supporting_facts":[["title",0]]}
4. {"action":"ABORT"}

Return exactly one JSON action.
```

---

## 14. Acceptance criteria

The implementation is acceptable only if all conditions hold:

1. `pytest -q` passes.
2. `bash scripts/run_smoke.sh` completes on CPU without downloading LLM weights.
3. The validator rejects outputs that contain hidden reasoning fields or unsupported spans.
4. The supervision builder produces non-empty `tool_sft.jsonl` and `controller_sft.jsonl` on the tiny fixture.
5. Oracle ablations run and produce `metrics.json`.
6. Eval output includes both task metrics and cost metrics.
7. The README documents:
   - base-model choices;
   - exact commands for smoke, data build, SFT, frozen eval, unfrozen eval;
   - expected output files;
   - known limitations.
8. No unit test depends on network access or GPU access.
9. Model-backed components are behind explicit CLI flags and fail gracefully with actionable install/model-loading errors.

---

## 15. Minimal README content to include

The README should contain these sections:

```text
# Protocolized Neural Tool Distillation for HotpotQA

## Goal
## Algorithmic idea
## Base models
## Installation
## Data
## Tool protocol
## Smoke test
## Build supervision
## Train tool LoRA
## Train controller LoRA
## Frozen-tool GRPO evaluation
## Alternating tool adaptation
## Oracle ablations
## Metrics
## Expected first-pass results
## Limitations
```

In `Expected first-pass results`, state hypotheses, not fabricated numbers:

- protocol frozen should reduce paragraph/token cost relative to ReAct-read at comparable support F1 if the protocol is adequate;
- unfrozen may improve in-domain support extraction but may not improve OOD/generalized splits;
- oracle-selector/learned-tool and learned-selector/oracle-tool identify whether the bottleneck is the model-tool or controller.

---

## 16. Efficient validation plan

Implement and run in this order.

### Phase 0: code correctness

```bash
pip install -e '.[dev]'
pytest -q
bash scripts/run_smoke.sh
```

### Phase 1: no-training ablations

```bash
bash scripts/eval_oracle_ablations.sh
```

Expected output: metrics for oracle selector/tool combinations on tiny fixtures and optionally first 100 validation examples.

### Phase 2: small SFT data build

```bash
python -m pntd.data.build_supervision \
  --dataset hotpotqa/hotpot_qa \
  --config distractor \
  --split train \
  --max-examples 5000 \
  --out-dir data/processed/hotpotqa_5k
```

### Phase 3: minimal LoRA training

```bash
bash scripts/train_minimal_lora.sh
```

The script may be a template if GPU is unavailable, but it must contain valid commands and clear comments.

### Phase 4: protocol evaluation

Run C-F first:

```bash
python -m pntd.eval.run_eval --config configs/hotpotqa_protocol.yaml --controller runs/controller_qwen3_4b_lora --tool runs/tool_qwen3_4b_lora --split validation --max-examples 1000 --out runs/eval/protocol_frozen.json
python -m pntd.eval.oracle_ablations --config configs/hotpotqa_protocol.yaml --split validation --max-examples 1000 --out runs/eval/oracle_ablations.json
```

Only after C-F works should A/B baselines be improved.

---

## 17. Notes on implementation shortcuts

Acceptable shortcuts for first pass:

- Use heuristic controller/tool for tests.
- Implement model-backed wrappers with clear interfaces but do not require training to run in CI.
- Make `frozen_tool_grpo.py` support a `--dry-run` mode that computes log-prob placeholders if no model is loaded.
- Implement A/B baselines minimally at first.

Unacceptable shortcuts:

- Allowing controller to see all paragraph text in protocol mode.
- Letting `PACK_EVIDENCE` output final answers.
- Counting only output tokens while ignoring repeated context/tool-input tokens.
- Reporting compression without task metrics.
- Omitting oracle ablations.
- Building tests that require large downloads.

---

## 18. Final deliverable summary expected from Codex

When finished, summarize:

1. files created/modified;
2. commands run;
3. test results;
4. known limitations;
5. next recommended experiment command.

Do not invent experimental numbers unless actually produced by a run.
