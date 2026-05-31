from __future__ import annotations

from typing import Any, Protocol


class EvidenceTool(Protocol):
    def __call__(self, input_obj: dict[str, Any]) -> dict[str, Any]:
        ...
