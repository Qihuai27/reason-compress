from pathlib import Path

from pntd.data.build_supervision import build_supervision
from pntd.data.hotpotqa import load_hotpotqa_json


def test_supervision_builder_writes_nonempty_jsonl(tmp_path: Path):
    examples = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")

    metadata = build_supervision(examples, tmp_path, split="train")

    assert metadata["n_tool_records"] > 0
    assert metadata["n_controller_records"] > 0
    assert (tmp_path / "tool_sft.jsonl").read_text(encoding="utf-8").strip()
    assert (tmp_path / "controller_sft.jsonl").read_text(encoding="utf-8").strip()
    assert (tmp_path / "metadata.json").exists()
