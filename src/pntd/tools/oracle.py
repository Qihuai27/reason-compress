from __future__ import annotations

from typing import Any

from pntd.data.hotpotqa import HotpotExample


class OracleEvidenceTool:
    def __init__(self, example: HotpotExample, max_support: int = 2):
        self.example = example
        self.max_support = max_support

    def __call__(self, input_obj: dict[str, Any]) -> dict[str, Any]:
        paragraphs = input_obj.get("input", {}).get("paragraphs", [])
        support: list[dict[str, Any]] = []
        selected = {paragraph.get("title") for paragraph in paragraphs}
        title_to_sentences = {
            paragraph.title: paragraph.sentences for paragraph in self.example.context if paragraph.title in selected
        }
        for fact in self.example.supporting_facts:
            if fact.title not in selected:
                continue
            sentences = title_to_sentences.get(fact.title, [])
            if fact.sent_id >= len(sentences):
                continue
            sentence = sentences[fact.sent_id]
            if self.example.answer and self.example.answer in sentence:
                value = self.example.answer
            else:
                value = sentence
            support.append(
                {
                    "title": fact.title,
                    "sent_id": fact.sent_id,
                    "role": "answer_bearing",
                    "span": sentence,
                    "slot": {
                        "name": "evidence",
                        "value": value,
                        "value_type": "text",
                    },
                }
            )
            if len(support) >= self.max_support:
                break
        return {"status": "ok" if support else "insufficient", "support": support, "missing": []}
