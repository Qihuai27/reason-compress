from __future__ import annotations

import re

from pntd.protocol.schema import ActionType, ControllerAction
from pntd.protocol.state import ProtocolState


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class HeuristicController:
    def __call__(self, state: ProtocolState) -> ControllerAction:
        if state.support_atoms and state.step > 0:
            answer = state.support_atoms[-1].slot_value or state.support_atoms[-1].span
            return ControllerAction(
                action=ActionType.ANSWER,
                answer=answer,
                supporting_facts=[atom.fact() for atom in state.support_atoms],
            )

        question_tokens = _tokens(state.question)
        unread = [title for title in state.titles if title not in state.read_titles]
        if not unread:
            return ControllerAction(action=ActionType.ABORT)
        ranked = sorted(unread, key=lambda title: (-len(question_tokens & _tokens(title)), title))
        return ControllerAction(action=ActionType.PACK_EVIDENCE, titles=ranked[:2])
