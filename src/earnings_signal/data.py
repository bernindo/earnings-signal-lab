from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFAULT_TICKERS, LM_PATH, LM_URL, STRUX_PATH, TRANSCRIPTS_URL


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


def select_balanced_sample(
    transcript_path: Path = STRUX_PATH,
    tickers: Iterable[str] = DEFAULT_TICKERS,
    calls_per_ticker: int = 4,
) -> pd.DataFrame:
    frame = pd.read_parquet(transcript_path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    chosen = []
    for ticker in tickers:
        rows = frame.loc[frame["ticker"].eq(ticker)].sort_values("date").tail(calls_per_ticker)
        if len(rows) != calls_per_ticker:
            raise ValueError(f"{ticker} has {len(rows)} usable calls; expected {calls_per_ticker}")
        chosen.append(rows)
    sample = pd.concat(chosen, ignore_index=True).sort_values(["ticker", "date"])
    if sample.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date pairs in selected sample")
    return sample.reset_index(drop=True)

