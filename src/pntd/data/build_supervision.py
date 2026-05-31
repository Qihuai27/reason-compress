from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pntd.data.hotpotqa import HotpotExample, load_examples
from pntd.protocol.schema import ActionType, ControllerAction, build_pack_evidence_input, pack_output_to_atoms
from pntd.protocol.state import ProtocolState
from pntd.tools.oracle import OracleEvidenceTool


TOOL_SYSTEM = "You are PACK_EVIDENCE. Output only valid JSON matching the schema. Do not answer the question."
CONTROLLER_SYSTEM = "You are a protocol controller. Output only one JSON action."


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _support_titles(example: HotpotExample) -> list[str]:
    titles: list[str] = []
    for fact in example.supporting_facts:
        if fact.title not in titles:
            titles.append(fact.title)
    return titles


def build_tool_records(example: HotpotExample) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    oracle = OracleEvidenceTool(example)
    support_titles = set(_support_titles(example))
    record_idx = 0

    for title in sorted(support_titles):
        input_obj = build_pack_evidence_input(example, [title])
        output_obj = oracle(input_obj)
        records.append(
            {
                "id": f"{example.id}::tool::{record_idx}",
                "messages": [
                    {"role": "system", "content": TOOL_SYSTEM},
                    {"role": "user", "content": _json(input_obj)},
                    {"role": "assistant", "content": _json(output_obj)},
                ],
                "metadata": {"source_id": example.id, "label": "positive", "titles": [title]},
            }
        )
        record_idx += 1

    for paragraph in example.context:
        if paragraph.title in support_titles:
            continue
        input_obj = build_pack_evidence_input(example, [paragraph.title])
        output_obj = {"status": "insufficient", "support": [], "missing": []}
        records.append(
            {
                "id": f"{example.id}::tool::{record_idx}",
                "messages": [
                    {"role": "system", "content": TOOL_SYSTEM},
                    {"role": "user", "content": _json(input_obj)},
                    {"role": "assistant", "content": _json(output_obj)},
                ],
                "metadata": {"source_id": example.id, "label": "negative", "titles": [paragraph.title]},
            }
        )
        record_idx += 1
        if record_idx >= len(support_titles) + 2:
            break
    return records


def _controller_groups(example: HotpotExample) -> list[list[str]]:
    titles = _support_titles(example)
    if example.type == "comparison" and len(titles) >= 2:
        return [titles[:2]]
    return [[title] for title in titles]


def build_controller_records(example: HotpotExample, split: str = "train") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    oracle = OracleEvidenceTool(example)
    state = ProtocolState(question=example.question, titles=[paragraph.title for paragraph in example.context])

    step = 0
    for group in _controller_groups(example):
        action = ControllerAction(action=ActionType.PACK_EVIDENCE, titles=group)
        records.append(
            {
                "id": f"{example.id}::controller::{step}",
                "messages": [
                    {"role": "system", "content": CONTROLLER_SYSTEM},
                    {"role": "user", "content": _json(state.to_dict())},
                    {"role": "assistant", "content": _json(action.to_dict())},
                ],
                "metadata": {"source_id": example.id, "step": step, "split": split},
            }
        )
        tool_output = oracle(build_pack_evidence_input(example, group, state))
        atoms, slots = pack_output_to_atoms(tool_output)
        state.support_atoms.extend(atoms)
        state.belief_slots.extend(slots)
        state.read_titles.update(group)
        state.step += 1
        step += 1

    answer_action = ControllerAction(
        action=ActionType.ANSWER,
        answer=example.answer,
        supporting_facts=[(fact.title, fact.sent_id) for fact in example.supporting_facts],
    )
    records.append(
        {
            "id": f"{example.id}::controller::{step}",
            "messages": [
                {"role": "system", "content": CONTROLLER_SYSTEM},
                {"role": "user", "content": _json(state.to_dict())},
                {"role": "assistant", "content": _json(answer_action.to_dict())},
            ],
            "metadata": {"source_id": example.id, "step": step, "split": split},
        }
    )
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(_json(row) + "\n")


def build_supervision(
    examples: list[HotpotExample],
    out_dir: str | Path,
    split: str = "train",
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tool_records: list[dict[str, Any]] = []
    controller_records: list[dict[str, Any]] = []
    for example in examples:
        tool_records.extend(build_tool_records(example))
        controller_records.extend(build_controller_records(example, split=split))

    write_jsonl(out_path / "tool_sft.jsonl", tool_records)
    write_jsonl(out_path / "controller_sft.jsonl", controller_records)
    metadata = {
        "n_examples": len(examples),
        "n_tool_records": len(tool_records),
        "n_controller_records": len(controller_records),
        "split": split,
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build protocol SFT data from HotpotQA.")
    parser.add_argument("--local-json", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--config", default="distractor")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = load_examples(
        local_json=args.local_json,
        dataset=args.dataset,
        dataset_config=args.config,
        split=args.split,
        max_examples=args.max_examples,
    )
    metadata = build_supervision(examples, args.out_dir, split=args.split)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
