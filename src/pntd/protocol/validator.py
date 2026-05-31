from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


HIDDEN_REASONING_KEYS = {"answer", "final_answer", "rationale", "chain_of_thought", "thought"}
ALLOWED_TOP_LEVEL_KEYS = {"status", "support", "missing"}
ALLOWED_STATUS = {"ok", "insufficient"}


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


@dataclass
class ValidationResult:
    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    output: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": [error.to_dict() for error in self.errors]}


def _parse_json(obj: str | dict[str, Any]) -> tuple[dict[str, Any] | None, list[ValidationIssue]]:
    if isinstance(obj, dict):
        return obj, []
    try:
        parsed = json.loads(obj)
    except json.JSONDecodeError as exc:
        return None, [ValidationIssue("$", f"invalid JSON: {exc}")]
    if not isinstance(parsed, dict):
        return None, [ValidationIssue("$", "output must be a JSON object")]
    return parsed, []


def _find_hidden_keys(obj: Any, path: str = "$") -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            current_path = f"{path}.{key}"
            if key in HIDDEN_REASONING_KEYS:
                issues.append(ValidationIssue(current_path, f"hidden reasoning/final-answer field is forbidden: {key}"))
            issues.extend(_find_hidden_keys(value, current_path))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            issues.extend(_find_hidden_keys(value, f"{path}[{idx}]"))
    return issues


def _paragraph_sentence_map(input_obj: dict[str, Any]) -> dict[str, dict[int, str]]:
    paragraphs = input_obj.get("input", {}).get("paragraphs", [])
    mapping: dict[str, dict[int, str]] = {}
    for paragraph in paragraphs:
        title = str(paragraph.get("title"))
        mapping[title] = {}
        for sentence in paragraph.get("sentences", []):
            mapping[title][int(sentence.get("sent_id"))] = str(sentence.get("text", ""))
    return mapping


def validate_pack_evidence_output(input_obj: dict[str, Any], output_obj: str | dict[str, Any]) -> ValidationResult:
    output, errors = _parse_json(output_obj)
    if output is None:
        return ValidationResult(ok=False, errors=errors)

    errors.extend(_find_hidden_keys(output))
    unknown = set(output) - ALLOWED_TOP_LEVEL_KEYS
    for key in sorted(unknown):
        errors.append(ValidationIssue(f"$.{key}", "unknown top-level key"))

    status = output.get("status")
    if status not in ALLOWED_STATUS:
        errors.append(ValidationIssue("$.status", "status must be 'ok' or 'insufficient'"))

    support = output.get("support")
    if not isinstance(support, list):
        errors.append(ValidationIssue("$.support", "support must be a list"))
        support = []

    missing = output.get("missing")
    if not isinstance(missing, list):
        errors.append(ValidationIssue("$.missing", "missing must be a list"))

    constraints = input_obj.get("input", {}).get("constraints", {})
    max_support = int(constraints.get("max_support", 2))
    if len(support) > max_support:
        errors.append(ValidationIssue("$.support", f"support exceeds max_support={max_support}"))
    if status == "ok" and not support:
        errors.append(ValidationIssue("$.support", "status 'ok' requires non-empty support"))

    sentence_map = _paragraph_sentence_map(input_obj)
    for idx, item in enumerate(support):
        path = f"$.support[{idx}]"
        if not isinstance(item, dict):
            errors.append(ValidationIssue(path, "support item must be an object"))
            continue
        title = str(item.get("title"))
        if title not in sentence_map:
            errors.append(ValidationIssue(f"{path}.title", "support title is not in input paragraphs"))
            continue
        try:
            sent_id = int(item.get("sent_id"))
        except (TypeError, ValueError):
            errors.append(ValidationIssue(f"{path}.sent_id", "sent_id must be an integer"))
            continue
        if sent_id not in sentence_map[title]:
            errors.append(ValidationIssue(f"{path}.sent_id", "sent_id does not exist for title"))
            continue

        sentence = sentence_map[title][sent_id]
        span = str(item.get("span", ""))
        if not span or span not in sentence:
            errors.append(ValidationIssue(f"{path}.span", "span must be an exact substring of the referenced sentence"))

        slot = item.get("slot")
        if slot is not None:
            if not isinstance(slot, dict):
                errors.append(ValidationIssue(f"{path}.slot", "slot must be an object"))
            else:
                value = slot.get("value")
                value_type = slot.get("value_type")
                if value is not None and value_type != "boolean" and str(value) not in sentence:
                    errors.append(ValidationIssue(f"{path}.slot.value", "slot.value must be copied from the referenced sentence"))

    return ValidationResult(ok=not errors, errors=errors, output=output)
