from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from pntd.data.hotpotqa import HotpotExample, Paragraph
from pntd.protocol.state import ProtocolState


class ActionType(str, Enum):
    PACK_EVIDENCE = "PACK_EVIDENCE"
    ANSWER = "ANSWER"
    ABORT = "ABORT"


@dataclass(frozen=True)
class ControllerAction:
    action: ActionType
    titles: list[str] | None = None
    answer: str | None = None
    supporting_facts: list[tuple[str, int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.action is ActionType.PACK_EVIDENCE:
            return {"action": self.action.value, "titles": list(self.titles or [])}
        if self.action is ActionType.ANSWER:
            return {
                "action": self.action.value,
                "answer": self.answer or "",
                "supporting_facts": [[title, sent_id] for title, sent_id in self.supporting_facts or []],
            }
        return {"action": self.action.value}


def parse_controller_action(obj: dict[str, Any] | ControllerAction) -> ControllerAction:
    if isinstance(obj, ControllerAction):
        return obj
    action = ActionType(obj.get("action"))
    if action is ActionType.PACK_EVIDENCE:
        return ControllerAction(action=action, titles=[str(title) for title in obj.get("titles", [])])
    if action is ActionType.ANSWER:
        facts = [(str(title), int(sent_id)) for title, sent_id in obj.get("supporting_facts", [])]
        return ControllerAction(action=action, answer=str(obj.get("answer", "")), supporting_facts=facts)
    return ControllerAction(action=action)


def paragraph_to_pack_dict(paragraph: Paragraph) -> dict[str, Any]:
    return {
        "title": paragraph.title,
        "sentences": [{"sent_id": idx, "text": sentence} for idx, sentence in enumerate(paragraph.sentences)],
    }


def build_pack_evidence_input(
    example: HotpotExample,
    titles: list[str],
    state: ProtocolState | None = None,
    max_support: int = 2,
) -> dict[str, Any]:
    title_to_paragraph = example.title_to_paragraph
    paragraphs = [paragraph_to_pack_dict(title_to_paragraph[title]) for title in titles]
    if state is None:
        supporting_facts: list[dict[str, Any]] = []
        slots: list[dict[str, Any]] = []
    else:
        supporting_facts = [{"title": atom.title, "sent_id": atom.sent_id} for atom in state.support_atoms]
        slots = [slot.to_dict() for slot in state.belief_slots]
    return {
        "tool": "PACK_EVIDENCE",
        "input": {
            "question": example.question,
            "paragraphs": paragraphs,
            "current_belief": {"supporting_facts": supporting_facts, "slots": slots},
            "constraints": {"max_support": max_support, "allow_final_answer": False},
        },
    }


def pack_output_to_atoms(output_obj: dict[str, Any]):
    from pntd.protocol.state import BeliefSlot, SupportAtom

    atoms: list[SupportAtom] = []
    slots: list[BeliefSlot] = []
    for item in output_obj.get("support", []):
        slot_obj = item.get("slot") or {}
        atom = SupportAtom(
            title=str(item["title"]),
            sent_id=int(item["sent_id"]),
            role=str(item.get("role", "answer_bearing")),
            span=str(item.get("span", "")),
            slot_name=slot_obj.get("name"),
            slot_value=slot_obj.get("value"),
            value_type=slot_obj.get("value_type"),
        )
        atoms.append(atom)
        if slot_obj:
            slots.append(
                BeliefSlot(
                    name=str(slot_obj.get("name", "evidence")),
                    value=slot_obj.get("value"),
                    source=(atom.title, atom.sent_id),
                )
            )
    return atoms, slots
