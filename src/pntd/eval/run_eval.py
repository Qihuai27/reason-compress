from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pntd.controllers.heuristic import HeuristicController
from pntd.controllers.llm_controller import LLMController
from pntd.controllers.oracle import OracleController
from pntd.data.hotpotqa import HotpotExample, load_examples
from pntd.env.protocol_env import EnvConfig, ProtocolEnv
from pntd.metrics.cost import aggregate_dicts
from pntd.metrics.hotpot_metrics import hotpot_metrics, support_sentence_recall_given_title, support_title_recall
from pntd.tools.heuristic import HeuristicEvidenceTool
from pntd.tools.llm_tool import LLMEvidenceTool
from pntd.tools.oracle import OracleEvidenceTool


def parse_simple_yaml(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    config: dict[str, Any] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value == "":
            parsed: Any = None
        elif value.lower() in {"true", "false"}:
            parsed = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value.strip("'\"")
        config[key.strip()] = parsed
    return config


def env_config_from_dict(config: dict[str, Any]) -> EnvConfig:
    return EnvConfig(
        t_max=int(config.get("t_max", 3)),
        max_support=int(config.get("max_support", 2)),
        eta_support=float(config.get("eta_support", 0.5)),
        lambda_paragraph=float(config.get("lambda_paragraph", 0.02)),
        lambda_call=float(config.get("lambda_call", 0.01)),
        lambda_tool_token=float(config.get("lambda_tool_token", 0.002)),
        lambda_controller_token=float(config.get("lambda_controller_token", 0.002)),
        lambda_invalid=float(config.get("lambda_invalid", 1.0)),
    )


def make_tool(spec: str, example: HotpotExample):
    if spec == "oracle":
        return OracleEvidenceTool(example)
    if spec == "heuristic":
        return HeuristicEvidenceTool()
    return LLMEvidenceTool(spec)


def make_controller(spec: str, example: HotpotExample):
    if spec == "oracle":
        return OracleController(example)
    if spec == "heuristic":
        return HeuristicController()
    return LLMController(spec)


def artifact_dir_for_out(out: str | Path) -> tuple[Path, Path | None]:
    path = Path(out)
    if path.suffix == ".json":
        return path.with_suffix(""), path
    return path, None


def run_one(
    example: HotpotExample,
    *,
    controller_spec: str,
    tool_spec: str,
    cfg: EnvConfig,
) -> dict[str, Any]:
    env = ProtocolEnv(example, make_tool(tool_spec, example), cfg)
    controller = make_controller(controller_spec, example)
    state = env.reset()
    actions: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    done = False
    reward = 0.0
    info: dict[str, Any] = {}

    while not done:
        action = controller(state)
        state, observation, reward, done, info = env.step(action)
        actions.append(action.to_dict())
        observations.append(observation.to_dict())
        if len(actions) > cfg.t_max + 2:
            raise RuntimeError(f"controller did not terminate for example {example.id}")

    support_pred = env.support_pred or [atom.fact() for atom in state.support_atoms]
    metrics = hotpot_metrics(
        answer_pred=env.answer_pred,
        answer_gold=example.answer,
        support_pred=support_pred,
        support_gold=[(fact.title, fact.sent_id) for fact in example.supporting_facts],
    )
    metrics["reward"] = reward
    metrics["support_title_recall"] = support_title_recall(
        support_pred, [(fact.title, fact.sent_id) for fact in example.supporting_facts]
    )
    metrics["support_sentence_recall_given_title"] = support_sentence_recall_given_title(
        support_pred, [(fact.title, fact.sent_id) for fact in example.supporting_facts]
    )

    cost = info.get("cost", env.info().get("cost", {}))
    cost["invalid_rate"] = cost.get("n_invalid", 0) / max(1, len(actions))
    cost["avg_steps"] = state.step
    cost["wall_clock_seconds_per_example"] = cost.get("wall_clock_seconds", 0.0)
    total_paragraphs = max(1, len(example.context))
    cost["compression_vs_react_read"] = 1.0 - (cost.get("n_paragraph_read", 0) / total_paragraphs)

    return {
        "id": example.id,
        "question": example.question,
        "actions": actions,
        "observations": observations,
        "answer_pred": env.answer_pred,
        "support_pred": [[title, sent_id] for title, sent_id in support_pred],
        "answer_gold": example.answer,
        "support_gold": [[fact.title, fact.sent_id] for fact in example.supporting_facts],
        "metrics": metrics,
        "cost": cost,
        "invalid_events": cost.get("invalid_events", []),
        "type": example.type,
        "level": example.level,
    }


def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    task = aggregate_dicts([row["metrics"] for row in rows])
    cost = aggregate_dicts(
        [
            {key: value for key, value in row["cost"].items() if isinstance(value, (int, float))}
            for row in rows
        ]
    )
    out: dict[str, Any] = {**task, **cost, "n_examples": len(rows)}
    for group_key in ("type", "level"):
        values = sorted({row.get(group_key) for row in rows if row.get(group_key)})
        for value in values:
            group_rows = [row for row in rows if row.get(group_key) == value]
            for metric_name, metric_value in aggregate_dicts([row["metrics"] for row in group_rows]).items():
                out[f"by_{group_key}.{value}.{metric_name}"] = metric_value
    return out


def write_outputs(rows: list[dict[str, Any]], out: str | Path) -> dict[str, Any]:
    artifact_dir, summary_file = artifact_dir_for_out(out)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    metrics = aggregate_results(rows)
    (artifact_dir / "predictions.json").write_text(
        json.dumps(
            [{"id": row["id"], "answer": row["answer_pred"], "supporting_facts": row["support_pred"]} for row in rows],
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (artifact_dir / "trajectories.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (artifact_dir / "costs.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"id": row["id"], **row["cost"]}, ensure_ascii=False, sort_keys=True) + "\n")
    if summary_file is not None:
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics


def run_eval(
    *,
    config_path: str | Path | None,
    controller: str,
    tool: str,
    split: str | None,
    max_examples: int | None,
    out: str | Path,
) -> dict[str, Any]:
    config = parse_simple_yaml(config_path)
    examples = load_examples(
        local_json=config.get("local_json"),
        dataset=config.get("dataset"),
        dataset_config=config.get("dataset_config") or "distractor",
        split=split or config.get("split") or "validation",
        max_examples=max_examples,
    )
    cfg = env_config_from_dict(config)
    rows = [run_one(example, controller_spec=controller, tool_spec=tool, cfg=cfg) for example in examples]
    return write_outputs(rows, out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate protocol controllers/tools.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_eval(
        config_path=args.config,
        controller=args.controller,
        tool=args.tool,
        split=args.split,
        max_examples=args.max_examples,
        out=args.out,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
