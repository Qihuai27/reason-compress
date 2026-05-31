from __future__ import annotations

import re
import string
from typing import Iterable


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_em(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def answer_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    overlap = sum(min(pred_tokens.count(token), gold_tokens.count(token)) for token in common)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def support_scores(
    prediction: Iterable[tuple[str, int]],
    gold: Iterable[tuple[str, int]],
) -> tuple[float, float]:
    pred_set = set(prediction)
    gold_set = set(gold)
    em = float(pred_set == gold_set)
    if not pred_set and not gold_set:
        return em, 1.0
    if not pred_set or not gold_set:
        return em, 0.0
    overlap = len(pred_set & gold_set)
    if overlap == 0:
        return em, 0.0
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    return em, 2 * precision * recall / (precision + recall)


def hotpot_metrics(
    *,
    answer_pred: str,
    answer_gold: str,
    support_pred: Iterable[tuple[str, int]],
    support_gold: Iterable[tuple[str, int]],
) -> dict[str, float]:
    ans_em = answer_em(answer_pred, answer_gold)
    ans_f1 = answer_f1(answer_pred, answer_gold)
    sup_em, sup_f1 = support_scores(support_pred, support_gold)
    return {
        "answer_em": ans_em,
        "answer_f1": ans_f1,
        "support_em": sup_em,
        "support_f1": sup_f1,
        "joint_em": float(ans_em == 1.0 and sup_em == 1.0),
        "joint_f1": ans_f1 * sup_f1,
    }


def support_title_recall(
    prediction: Iterable[tuple[str, int]],
    gold: Iterable[tuple[str, int]],
) -> float:
    pred_titles = {title for title, _ in prediction}
    gold_titles = {title for title, _ in gold}
    if not gold_titles:
        return 1.0
    return len(pred_titles & gold_titles) / len(gold_titles)


def support_sentence_recall_given_title(
    prediction: Iterable[tuple[str, int]],
    gold: Iterable[tuple[str, int]],
) -> float:
    pred_set = set(prediction)
    gold_set = set(gold)
    comparable = [fact for fact in gold_set if any(pred_title == fact[0] for pred_title, _ in pred_set)]
    if not comparable:
        return 0.0 if gold_set else 1.0
    return len(pred_set & set(comparable)) / len(comparable)
