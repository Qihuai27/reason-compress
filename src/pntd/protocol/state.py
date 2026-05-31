from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BeliefSlot:
    name: str
    value: str | None
    source: tuple[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        source = None if self.source is None else {"title": self.source[0], "sent_id": self.source[1]}
        return {"name": self.name, "value": self.value, "source": source}


@dataclass(frozen=True)
class SupportAtom:
    title: str
    sent_id: int
    role: str
    span: str
    slot_name: str | None = None
    slot_value: str | None = None
    value_type: str | None = None

    def fact(self) -> tuple[str, int]:
        return (self.title, self.sent_id)

    def to_dict(self) -> dict[str, Any]:
        slot = None
        if self.slot_name is not None:
            slot = {
                "name": self.slot_name,
                "value": self.slot_value,
                "value_type": self.value_type or "text",
            }
        return {
            "title": self.title,
            "sent_id": self.sent_id,
            "role": self.role,
            "span": self.span,
            "slot": slot,
        }


@dataclass
class ProtocolState:
    question: str
    titles: list[str]
    belief_slots: list[BeliefSlot] = field(default_factory=list)
    support_atoms: list[SupportAtom] = field(default_factory=list)
    read_titles: set[str] = field(default_factory=set)
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "titles": list(self.titles),
            "belief_slots": [slot.to_dict() for slot in self.belief_slots],
            "support_atoms": [atom.to_dict() for atom in self.support_atoms],
            "read_titles": sorted(self.read_titles),
            "step": self.step,
        }


@dataclass
class Observation:
    status: str
    payload: dict[str, Any]
    errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "payload": self.payload, "errors": self.errors}
