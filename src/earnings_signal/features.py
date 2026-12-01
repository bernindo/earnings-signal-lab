from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import HEDGE_WORDS, LM_PATH

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return value
    return [value]


def flatten_prepared(value: Any) -> str:
    return " ".join(str(item) for item in _list(value) if item is not None)


def flatten_qa(value: Any) -> str:
    chunks: list[str] = []
    for item in _list(value):
        if isinstance(item, dict):
            name = item.get("name", "")
            speech = " ".join(str(x) for x in _list(item.get("speech")))
            chunks.append(f"{name}: {speech}".strip())
        else:
            chunks.append(str(item))
    return " ".join(chunks)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "")]


def load_lm_lexicon(path: Path = LM_PATH) -> dict[str, set[str]]:
    frame = pd.read_csv(path, usecols=[
        "Word", "Negative", "Positive", "Uncertainty", "Litigious",
        "Strong_Modal", "Weak_Modal", "Constraining",
    ])
    frame["Word"] = frame["Word"].str.lower()
    categories = {}
    for column in frame.columns.drop("Word"):
        categories[column.lower()] = set(frame.loc[frame[column] > 0, "Word"])
    return categories


def count_terms(tokens: Iterable[str], terms: set[str]) -> int:
    counts = Counter(tokens)
    return sum(counts[word] for word in terms)


def matched_terms(tokens: Iterable[str], terms: set[str], limit: int = 12) -> str:
    counts = Counter(token for token in tokens if token in terms)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return "; ".join(f"{word}={count}" for word, count in ordered)


def extract_features(row: pd.Series, lexicon: dict[str, set[str]]) -> dict[str, Any]:
    prepared = flatten_prepared(row["prepared_remarks"])
    qa = flatten_qa(row["questions_and_answers"])
    full_text = f"{prepared} {qa}".strip()
    tokens = tokenize(full_text)
    prepared_tokens = tokenize(prepared)
    qa_tokens = tokenize(qa)
    n_words = max(len(tokens), 1)
    prepared_words = max(len(prepared_tokens), 1)
    qa_words = max(len(qa_tokens), 1)

    counts = {name: count_terms(tokens, words) for name, words in lexicon.items()}
    positive = counts["positive"]
    negative = counts["negative"]
    hedge_count = count_terms(tokens, HEDGE_WORDS)
    qa_hedge_count = count_terms(qa_tokens, HEDGE_WORDS)
    prepared_hedge_count = count_terms(prepared_tokens, HEDGE_WORDS)
    polarity_denominator = max(positive + negative, 1)
    net_tone = (positive - negative) / polarity_denominator

    return {
        "ticker": row["ticker"],
        "date": pd.Timestamp(row["date"]).date().isoformat(),
        "word_count": len(tokens),
        "prepared_word_count": len(prepared_tokens),
        "qa_word_count": len(qa_tokens),
        "qa_word_share": len(qa_tokens) / n_words,
        "positive_count": positive,
        "negative_count": negative,
        "uncertainty_count": counts["uncertainty"],
        "weak_modal_count": counts["weak_modal"],
        "strong_modal_count": counts["strong_modal"],
        "constraining_count": counts["constraining"],
        "hedge_word_count": hedge_count,
        "prepared_hedge_count": prepared_hedge_count,
        "qa_hedge_count": qa_hedge_count,
        "hedge_rate_per_1k": 1000 * hedge_count / n_words,
        "prepared_hedge_rate_per_1k": 1000 * prepared_hedge_count / prepared_words,
        "qa_hedge_rate_per_1k": 1000 * qa_hedge_count / qa_words,
        "positive_rate_per_1k": 1000 * positive / n_words,
        "negative_rate_per_1k": 1000 * negative / n_words,
        "uncertainty_rate_per_1k": 1000 * counts["uncertainty"] / n_words,
        "net_tone": net_tone,
        "sentiment_score_0_10": float(np.clip(5 + 5 * net_tone, 0, 10)),
        "numeric_density_per_1k": 1000 * len(re.findall(r"\b\d+(?:\.\d+)?%?\b", full_text)) / n_words,
        "hedge_terms": matched_terms(tokens, HEDGE_WORDS),
        "positive_terms": matched_terms(tokens, lexicon["positive"]),
        "negative_terms": matched_terms(tokens, lexicon["negative"]),
        "uncertainty_terms": matched_terms(tokens, lexicon["uncertainty"]),
        "prepared_positive_rate_per_1k": 1000 * count_terms(prepared_tokens, lexicon["positive"]) / prepared_words,
        "prepared_negative_rate_per_1k": 1000 * count_terms(prepared_tokens, lexicon["negative"]) / prepared_words,
        "qa_positive_rate_per_1k": 1000 * count_terms(qa_tokens, lexicon["positive"]) / qa_words,
        "qa_negative_rate_per_1k": 1000 * count_terms(qa_tokens, lexicon["negative"]) / qa_words,
    }


def build_signal_frame(sample: pd.DataFrame, lexicon_path: Path = LM_PATH) -> pd.DataFrame:
    lexicon = load_lm_lexicon(lexicon_path)
    return pd.DataFrame(extract_features(row, lexicon) for _, row in sample.iterrows())

