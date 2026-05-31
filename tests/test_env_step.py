from pntd.controllers.oracle import OracleController
from pntd.data.hotpotqa import load_hotpotqa_json
from pntd.env.protocol_env import EnvConfig, ProtocolEnv
from pntd.tools.oracle import OracleEvidenceTool


def test_oracle_env_runs_to_answer_without_raw_text_in_state():
    example = load_hotpotqa_json("tests/fixtures/hotpot_tiny.json")[0]
    env = ProtocolEnv(example, OracleEvidenceTool(example), EnvConfig())
    controller = OracleController(example)
    state = env.reset()

    assert "located in Paris" not in str(state.to_dict())
    done = False
    reward = 0.0
    while not done:
        state, observation, reward, done, info = env.step(controller(state))

    assert reward > 1.0
    assert info["cost"]["n_tool_calls"] >= 1
    assert env.answer_pred == "Paris"
