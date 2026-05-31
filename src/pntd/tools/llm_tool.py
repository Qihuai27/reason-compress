from __future__ import annotations

from typing import Any


class LLMEvidenceTool:
    def __init__(self, model_path: str, **_: Any):
        self.model_path = model_path

    def __call__(self, input_obj: dict[str, Any]) -> dict[str, Any]:
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LLMEvidenceTool requires optional model dependencies and local weights. "
                "Install with `uv pip install -e '.[model]'`, configure HF_HOME/HF_HUB_CACHE, "
                f"and ensure the model is cached: {self.model_path}"
            ) from exc
        raise NotImplementedError(
            "LLMEvidenceTool is an interface placeholder in the Mac smoke scaffold. "
            "Wire generation/parsing here on a GPU machine."
        )
