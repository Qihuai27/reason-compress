from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from pntd.data.hotpotqa import HotpotExample
from pntd.metrics.cost import estimate_tokens
from pntd.metrics.hotpot_metrics import hotpot_metrics
from pntd.protocol.schema import (
    ActionType,
    ControllerAction,
    build_pack_evidence_input,
    pack_output_to_atoms,
    parse_controller_action,
)
from pntd.protocol.state import Observation, ProtocolState
from pntd.protocol.validator import validate_pack_evidence_output
from pntd.tools.base import EvidenceTool


@dataclass
class EnvConfig:
    t_max: int = 3
    max_support: int = 2
    eta_support: float = 0.5
    lambda_paragraph: float = 0.02
    lambda_call: float = 0.01
    lambda_tool_token: float = 0.002
    lambda_controller_token: float = 0.002
    lambda_invalid: float = 1.0


@dataclass
class EnvCounters:
    n_tool_calls: int = 0
    n_paragraph_read: int = 0
    n_tool_tokens: int = 0
    n_controller_tokens: int = 0
    n_invalid: int = 0
    invalid_events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_tool_calls": self.n_tool_calls,
            "n_paragraph_read": self.n_paragraph_read,
            "n_tool_tokens": self.n_tool_tokens,
            "n_controller_tokens": self.n_controller_tokens,
            "n_invalid": self.n_invalid,
            "invalid_events": list(self.invalid_events),
        }


class ProtocolEnv:
    def __init__(self, example: HotpotExample, tool: EvidenceTool, cfg: EnvConfig):
        self.example = example
        self.tool = tool
        self.cfg = cfg
        self.state: ProtocolState | None = None
        self.counters = EnvCounters()
        self.answer_pred = ""
        self.support_pred: list[tuple[str, int]] = []
        self.start_time = perf_counter()

    def reset(self) -> ProtocolState:
        self.state = ProtocolState(
            question=self.example.question,
            titles=[paragraph.title for paragraph in self.example.context],
        )
        self.counters = EnvCounters()
        self.answer_pred = ""
        self.support_pred = []
        self.start_time = perf_counter()
        return self.state

    def step(
        self,
        action: ControllerAction | dict[str, Any],
    ) -> tuple[ProtocolState, Observation, float, bool, dict[str, Any]]:
        if self.state is None:
            self.reset()
        assert self.state is not None
        parsed = parse_controller_action(action)
        self.counters.n_controller_tokens += estimate_tokens(parsed.to_dict())

        if parsed.action is ActionType.PACK_EVIDENCE:
            obs = self._step_pack(parsed)
            done = self.state.step >= self.cfg.t_max
            reward = self._reward("", [atom.fact() for atom in self.state.support_atoms]) if done else 0.0
            return self.state, obs, reward, done, self.info()

        if parsed.action is ActionType.ANSWER:
            self.answer_pred = parsed.answer or ""
            self.support_pred = list(parsed.supporting_facts or [])
            metrics = self._metrics(self.answer_pred, self.support_pred)
            return self.state, Observation("answer", {"metrics": metrics}), self._reward(self.answer_pred, self.support_pred), True, self.info(metrics)

        self.counters.n_invalid += 1
        self.counters.invalid_events.append({"type": "abort", "message": "controller emitted ABORT"})
        return self.state, Observation("abort", {}), -self.cfg.lambda_invalid, True, self.info()

    def _step_pack(self, action: ControllerAction) -> Observation:
        assert self.state is not None
        titles = list(action.titles or [])
        title_set = {paragraph.title for paragraph in self.example.context}
        errors: list[dict[str, Any]] = []
        if not (1 <= len(titles) <= 2):
            errors.append({"path": "$.titles", "message": "PACK_EVIDENCE requires 1 or 2 titles"})
        if len(set(titles)) != len(titles):
            errors.append({"path": "$.titles", "message": "PACK_EVIDENCE titles must be unique"})
        for title in titles:
            if title not in title_set:
                errors.append({"path": "$.titles", "message": f"unknown title: {title}"})
        if errors:
            self.counters.n_invalid += 1
            self.counters.invalid_events.extend({"type": "invalid_action", **error} for error in errors)
            self.state.step += 1
            return Observation("invalid_action", {}, errors)

        tool_input = build_pack_evidence_input(self.example, titles, self.state, max_support=self.cfg.max_support)
        tool_output = self.tool(tool_input)
        self.counters.n_tool_calls += 1
        self.counters.n_paragraph_read += len(titles)
        self.counters.n_tool_tokens += estimate_tokens(tool_input) + estimate_tokens(tool_output)

        validation = validate_pack_evidence_output(tool_input, tool_output)
        self.state.step += 1
        if not validation.ok:
            errors = [issue.to_dict() for issue in validation.errors]
            self.counters.n_invalid += 1
            self.counters.invalid_events.extend({"type": "invalid_tool_output", **error} for error in errors)
            return Observation("invalid_tool_output", tool_output, errors)

        atoms, slots = pack_output_to_atoms(validation.output or tool_output)
        self.state.support_atoms.extend(atoms)
        self.state.belief_slots.extend(slots)
        self.state.read_titles.update(titles)
        return Observation("tool", validation.output or tool_output)

    def _metrics(self, answer: str, support: list[tuple[str, int]]) -> dict[str, float]:
        return hotpot_metrics(
            answer_pred=answer,
            answer_gold=self.example.answer,
            support_pred=support,
            support_gold=[(fact.title, fact.sent_id) for fact in self.example.supporting_facts],
        )

    def _reward(self, answer: str, support: list[tuple[str, int]]) -> float:
        metrics = self._metrics(answer, support)
        return (
            metrics["answer_f1"]
            + self.cfg.eta_support * metrics["support_f1"]
            - self.cfg.lambda_paragraph * self.counters.n_paragraph_read
            - self.cfg.lambda_call * self.counters.n_tool_calls
            - self.cfg.lambda_tool_token * (self.counters.n_tool_tokens / 1000.0)
            - self.cfg.lambda_controller_token * (self.counters.n_controller_tokens / 1000.0)
            - self.cfg.lambda_invalid * self.counters.n_invalid
        )

    def info(self, metrics: dict[str, float] | None = None) -> dict[str, Any]:
        elapsed = perf_counter() - self.start_time
        cost = self.counters.to_dict()
        cost["wall_clock_seconds"] = elapsed
        cost["steps"] = 0 if self.state is None else self.state.step
        return {"metrics": metrics or {}, "cost": cost}
