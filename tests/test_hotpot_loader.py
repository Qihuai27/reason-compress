from pntd.data.hotpotqa import load_hotpotqa_json


def test_load_tiny_fixture_normalizes_examples():
    examples = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")

    assert len(examples) == 2
    assert examples[0].id == "tiny_bridge_1"
    assert examples[0].context[0].title == "Eiffel Tower"
    assert examples[0].supporting_facts[1].title == "Paris"
    assert examples[1].type == "comparison"
