from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import LM_PATH, LM_URL, STRUX_PATH, TRANSCRIPTS_URL

REQUIRED_COLUMNS = {
    "ticker", "date", "prepared_remarks", "questions_and_answers",
}


def download_if_missing(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "earnings-signal-lab/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            destination.write_bytes(response.read())
    return destination


def ensure_raw_data() -> tuple[Path, Path]:
    return (
        download_if_missing(TRANSCRIPTS_URL, STRUX_PATH),
        download_if_missing(LM_URL, LM_PATH),
    )


def _has_content(value: object) -> bool:
    if value is None:
        return False
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return any(_has_content(item) for item in value)
    if isinstance(value, dict):
        return any(_has_content(item) for item in value.values())
    return bool(str(value).strip())


def select_analysis_sample(
    transcript_path: Path = STRUX_PATH,
    tickers: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select every usable call with a deterministic, outcome-blind rule."""
    frame = pd.read_parquet(transcript_path)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Transcript dataset is missing columns: {sorted(missing_columns)}")

    frame = frame.copy()
    frame["source_row"] = range(len(frame))
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()

    reasons = pd.Series("", index=frame.index, dtype="object")
    reasons.loc[frame["date"].isna()] = "invalid_date"
    reasons.loc[frame["ticker"].eq("")] = "missing_ticker"
    has_text = frame["prepared_remarks"].map(_has_content) | frame["questions_and_answers"].map(_has_content)
    reasons.loc[~has_text] = "empty_transcript"
    if tickers is not None:
        allowed = {str(ticker).strip().upper() for ticker in tickers}
        reasons.loc[~frame["ticker"].isin(allowed)] = "outside_requested_tickers"

    valid = frame.loc[reasons.eq("")].sort_values(["ticker", "date", "source_row"])
    duplicate = valid.duplicated(["ticker", "date"], keep="first")
    reasons.loc[valid.index[duplicate]] = "duplicate_ticker_date"
    sample = frame.loc[reasons.eq("")].sort_values(["ticker", "date", "source_row"])
    excluded = frame.loc[~reasons.eq(""), ["source_row", "ticker", "date"]].copy()
    excluded["reason"] = reasons.loc[excluded.index]
    excluded["date"] = excluded["date"].dt.date.astype("string")

    sample = sample.drop(columns="source_row").reset_index(drop=True)
    if sample.empty:
        raise ValueError("No usable transcript observations remain after validation")
    return sample, excluded.reset_index(drop=True)


def select_balanced_sample(
    transcript_path: Path = STRUX_PATH,
    tickers: Iterable[str] | None = None,
    calls_per_ticker: int = 4,
) -> pd.DataFrame:
    """Backward-compatible helper retained for the original 40-call experiment."""
    if tickers is None:
        raise ValueError("tickers must be supplied for a balanced sample")
    sample, _ = select_analysis_sample(transcript_path, tickers)
    chosen = []
    for ticker in tickers:
        rows = sample.loc[sample["ticker"].eq(str(ticker).upper())].tail(calls_per_ticker)
        if len(rows) != calls_per_ticker:
            raise ValueError(f"{ticker} has {len(rows)} usable calls; expected {calls_per_ticker}")
        chosen.append(rows)
    return pd.concat(chosen, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)

