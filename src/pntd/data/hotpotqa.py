from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Paragraph:
    title: str
    sentences: list[str]


@dataclass(frozen=True)
class SupportFact:
    title: str
    sent_id: int


@dataclass
class HotpotExample:
    id: str
    question: str
    answer: str
    context: list[Paragraph]
    supporting_facts: list[SupportFact]
    type: str | None = None
    level: str | None = None

    @property
    def title_to_paragraph(self) -> dict[str, Paragraph]:
        return {paragraph.title: paragraph for paragraph in self.context}

    @property
    def support_set(self) -> set[tuple[str, int]]:
        return {(fact.title, fact.sent_id) for fact in self.supporting_facts}


def _normalize_context(context: Any) -> list[Paragraph]:
    if isinstance(context, dict):
        titles = context.get("title", [])
        sentences = context.get("sentences", [])
        return [
            Paragraph(title=str(title), sentences=[str(sentence) for sentence in sent_list])
            for title, sent_list in zip(titles, sentences)
        ]

    paragraphs: list[Paragraph] = []
    for item in context or []:
        if isinstance(item, dict):
            title = item.get("title", "")
            sentences = item.get("sentences", [])
        else:
            title, sentences = item[0], item[1]
        paragraphs.append(Paragraph(title=str(title), sentences=[str(sentence) for sentence in sentences]))
    return paragraphs


def _normalize_supporting_facts(raw: Any) -> list[SupportFact]:
    if isinstance(raw, dict):
        titles = raw.get("title", [])
        sent_ids = raw.get("sent_id", [])
        return [SupportFact(str(title), int(sent_id)) for title, sent_id in zip(titles, sent_ids)]

    return [SupportFact(str(title), int(sent_id)) for title, sent_id in raw or []]


def normalize_record(record: dict[str, Any]) -> HotpotExample:
    return HotpotExample(
        id=str(record.get("_id") or record.get("id")),
        question=str(record["question"]),
        answer=str(record.get("answer", "")),
        context=_normalize_context(record.get("context", [])),
        supporting_facts=_normalize_supporting_facts(record.get("supporting_facts", [])),
        type=record.get("type"),
        level=record.get("level"),
    )


def load_hotpotqa_json(path: str | Path, max_examples: int | None = None) -> list[HotpotExample]:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "data" in raw:
        raw = raw["data"]
    examples = [normalize_record(item) for item in raw]
    return examples[:max_examples] if max_examples is not None else examples


def load_hf_hotpotqa(
    dataset_name: str,
    config_name: str,
    split: str,
    max_examples: int | None = None,
) -> list[HotpotExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "Loading Hugging Face datasets requires the optional model stack. "
            "Install it with: uv pip install -e '.[model]'"
        ) from exc

    dataset = load_dataset(dataset_name, config_name, split=split)
    if max_examples is not None:
        dataset = dataset.select(range(min(max_examples, len(dataset))))
    return [normalize_record(dict(item)) for item in dataset]


def load_examples(
    *,
    local_json: str | Path | None = None,
    dataset: str | None = None,
    dataset_config: str = "distractor",
    split: str = "validation",
    max_examples: int | None = None,
) -> list[HotpotExample]:
    if local_json:
        return load_hotpotqa_json(local_json, max_examples=max_examples)
    if dataset:
        return load_hf_hotpotqa(dataset, dataset_config, split, max_examples=max_examples)
    raise ValueError("Provide either local_json or dataset.")


def iter_support_paragraphs(example: HotpotExample) -> Iterable[Paragraph]:
    support_titles = {fact.title for fact in example.supporting_facts}
    for paragraph in example.context:
        if paragraph.title in support_titles:
            yield paragraph
