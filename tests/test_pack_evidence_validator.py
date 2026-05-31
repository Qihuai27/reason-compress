from pntd.data.hotpotqa import load_hotpotqa_json
from pntd.protocol.schema import build_pack_evidence_input
from pntd.protocol.validator import validate_pack_evidence_output


def test_validator_accepts_copied_span():
    example = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")[0]
    input_obj = build_pack_evidence_input(example, ["Eiffel Tower"])
    output = {
        "status": "ok",
        "support": [
            {
                "title": "Eiffel Tower",
                "sent_id": 0,
                "role": "answer_bearing",
                "span": "The Eiffel Tower is located in Paris.",
                "slot": {"name": "city", "value": "Paris", "value_type": "entity"},
            }
        ],
        "missing": [],
    }

    result = validate_pack_evidence_output(input_obj, output)

    assert result.ok, result.errors


def test_validator_rejects_hidden_reasoning_field():
    example = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")[0]
    input_obj = build_pack_evidence_input(example, ["Eiffel Tower"])
    output = {
        "status": "ok",
        "support": [],
        "missing": [],
        "thought": "I should answer Paris.",
    }

    result = validate_pack_evidence_output(input_obj, output)

    assert not result.ok
    assert any("forbidden" in issue.message for issue in result.errors)


def test_validator_rejects_unsupported_span():
    example = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")[0]
    input_obj = build_pack_evidence_input(example, ["Eiffel Tower"])
    output = {
        "status": "ok",
        "support": [
            {
                "title": "Eiffel Tower",
                "sent_id": 0,
                "role": "answer_bearing",
                "span": "Paris is the capital of France.",
                "slot": {"name": "city", "value": "Paris", "value_type": "entity"},
            }
        ],
        "missing": [],
    }

    result = validate_pack_evidence_output(input_obj, output)

    assert not result.ok
    assert any("span" in issue.path for issue in result.errors)
