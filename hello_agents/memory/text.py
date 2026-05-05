"""Text utilities shared by Memory and RAG."""

from __future__ import annotations

from collections import Counter
from typing import Iterable
import math
import re


TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize English words/numbers and compact CJK runs."""

    tokens: list[str] = []
    for raw in TOKEN_RE.findall((text or "").lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", raw):
            tokens.append(raw)
        else:
            tokens.extend(part for part in re.split(r"[-_]+", raw) if part)
    return tokens


def cosine_score(query: str, text: str) -> float:
    query_vector = Counter(tokenize(query))
    text_vector = Counter(tokenize(text))
    common = set(query_vector) & set(text_vector)
    numerator = sum(query_vector[key] * text_vector[key] for key in common)
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    text_norm = math.sqrt(sum(value * value for value in text_vector.values()))
    if query_norm == 0 or text_norm == 0:
        return 0.0
    return numerator / (query_norm * text_norm)


def rank_items(query: str, items: Iterable[dict], text_key: str = "content", limit: int = 5) -> list[dict]:
    ranked: list[dict] = []
    for item in items:
        score = cosine_score(query, str(item.get(text_key, "")))
        if not query:
            score = float(item.get("importance", 0.0))
        if score > 0:
            ranked.append({**item, "score": score})
    ranked.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return ranked[:limit]
