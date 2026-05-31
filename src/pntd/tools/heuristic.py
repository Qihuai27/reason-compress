from __future__ import annotations

import re
from typing import Any


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "did",
    "do",
    "does",
    "for",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
}


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in STOPWORDS}


class HeuristicEvidenceTool:
    def __call__(self, input_obj: dict[str, Any]) -> dict[str, Any]:
        payload = input_obj.get("input", {})
        question_tokens = _tokens(str(payload.get("question", "")))
        max_support = int(payload.get("constraints", {}).get("max_support", 2))
        candidates: list[tuple[int, str, int, str]] = []
        for paragraph in payload.get("paragraphs", []):
            title = str(paragraph.get("title", ""))
            title_tokens = _tokens(title)
            for sentence in paragraph.get("sentences", []):
                text = str(sentence.get("text", ""))
                sent_id = int(sentence.get("sent_id", 0))
                score = len(question_tokens & (_tokens(text) | title_tokens))
                candidates.append((score, title, sent_id, text))

        support: list[dict[str, Any]] = []
        for score, title, sent_id, text in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
            if score <= 0:
                continue
            support.append(
                {
                    "title": title,
                    "sent_id": sent_id,
                    "role": "answer_bearing",
                    "span": text,
                    "slot": {
                        "name": "evidence",
                        "value": text,
                        "value_type": "text",
                    },
                }
            )
            if len(support) >= max_support:
                break
        return {"status": "ok" if support else "insufficient", "support": support, "missing": []}
