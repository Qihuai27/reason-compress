from __future__ import annotations

from pntd.data.hotpotqa import HotpotExample
from pntd.protocol.schema import ActionType, ControllerAction
from pntd.protocol.state import ProtocolState


class OracleController:
    def __init__(self, example: HotpotExample):
        self.example = example

    def __call__(self, state: ProtocolState) -> ControllerAction:
        support_titles: list[str] = []
        for fact in self.example.supporting_facts:
            if fact.title not in support_titles:
                support_titles.append(fact.title)
        unread = [title for title in support_titles if title not in state.read_titles]
        if unread:
            return ControllerAction(action=ActionType.PACK_EVIDENCE, titles=unread[:2])
        return ControllerAction(
            action=ActionType.ANSWER,
            answer=self.example.answer,
            supporting_facts=[(fact.title, fact.sent_id) for fact in self.example.supporting_facts],
        )
