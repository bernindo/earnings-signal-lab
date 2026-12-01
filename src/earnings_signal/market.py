from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from .config import MARKET_CACHE_PATH


def _download_symbol(symbol: str, start: str, end: str, attempts: int = 3) -> pd.Series:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            data = yf.download(
                symbol, start=start, end=end, auto_adjust=True,
                progress=False, threads=False,
            )
            if data.empty:
                raise RuntimeError(f"No market prices returned for {symbol}")
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.rename(symbol)
            close.index = pd.to_datetime(close.index).tz_localize(None)
            return close.astype(float)
        except Exception as error:  # network/provider failures are retried
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Unable to download market prices for {symbol}: {last_error}")


def download_prices(
    tickers: Iterable[str],
    start: str,
    end: str,
    cache_path: Path | None = MARKET_CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    symbols = sorted(set(tickers) | {"SPY"})
    cached = pd.DataFrame()
    if cache_path and cache_path.exists() and not refresh:
        cached = pd.read_parquet(cache_path)
        cached.index = pd.to_datetime(cached.index).tz_localize(None)

    requested_start = pd.Timestamp(start)
    requested_end = pd.Timestamp(end)
    cache_covers_dates = (
        not cached.empty
        and cached.index.min() <= requested_start
        and cached.index.max() >= requested_end - pd.Timedelta(days=5)
    )
    missing = [symbol for symbol in symbols if symbol not in cached.columns or not cache_covers_dates]
    if missing:
        downloaded = []
        for symbol in missing:
            try:
                downloaded.append(_download_symbol(symbol, start, end))
            except RuntimeError as error:
                warnings.warn(str(error), RuntimeWarning)
        if not downloaded and cached.empty:
            raise RuntimeError("No requested market-price series could be downloaded")
        if downloaded:
            fresh = pd.concat(downloaded, axis=1)
            if cache_covers_dates:
                cached = pd.concat([cached.drop(columns=missing, errors="ignore"), fresh], axis=1)
            else:
                cached = fresh
            cached = cached.sort_index().dropna(how="all")
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cached.to_parquet(cache_path)

    available = [symbol for symbol in symbols if symbol in cached.columns]
    if "SPY" not in available:
        raise RuntimeError("SPY benchmark prices are unavailable")
    return cached.loc[:, available].sort_index()


def event_outcome(close: pd.DataFrame, ticker: str, event_date: str, horizon: int = 5) -> dict[str, float]:
    event = pd.Timestamp(event_date)
    stock = close[ticker].dropna()
    benchmark = close["SPY"].dropna()
    common = stock.index.intersection(benchmark.index)
    stock = stock.loc[common]
    benchmark = benchmark.loc[common]

    insertion = int(common.searchsorted(event, side="left"))
    baseline_index = insertion - 1
    if baseline_index < 0 or baseline_index + horizon >= len(common):
        raise ValueError(f"Insufficient price window for {ticker} on {event_date}")
    base_date = common[baseline_index]
    post_dates = common[baseline_index + 1 : baseline_index + horizon + 1]
    base_stock = float(stock.loc[base_date])
    base_spy = float(benchmark.loc[base_date])
    stock_path = stock.loc[post_dates].astype(float) / base_stock - 1
    spy_path = benchmark.loc[post_dates].astype(float) / base_spy - 1
    return {
        "baseline_date": base_date.date().isoformat(),
        "window_end_date": post_dates[-1].date().isoformat(),
        "return_5d": float(stock_path.iloc[-1]),
        "spy_return_5d": float(spy_path.iloc[-1]),
        "abnormal_return_5d": float(stock_path.iloc[-1] - spy_path.iloc[-1]),
        "drawdown_5d": float(min(0.0, stock_path.min())),
        "abnormal_drawdown_5d": float(min(0.0, (stock_path - spy_path).min())),
    }


def attach_market_outcomes(
    signals: pd.DataFrame,
    refresh_prices: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(signals["date"])
    start = (dates.min() - timedelta(days=14)).date().isoformat()
    end = (dates.max() + timedelta(days=30)).date().isoformat()
    close = download_prices(signals["ticker"].unique(), start, end, refresh=refresh_prices)
    outcomes: list[dict[str, float] | None] = []
    excluded = []
    for row in signals.itertuples():
        try:
            if row.ticker not in close.columns:
                raise ValueError(f"No price column for {row.ticker}")
            outcomes.append(event_outcome(close, row.ticker, row.date))
        except (KeyError, ValueError) as error:
            outcomes.append({})
            excluded.append({"ticker": row.ticker, "date": row.date, "reason": f"market_window: {error}"})
    outcome_frame = pd.DataFrame(outcomes)
    panel = pd.concat([signals.reset_index(drop=True), outcome_frame], axis=1)
    panel = panel.loc[panel["return_5d"].notna()].reset_index(drop=True)
    return panel, pd.DataFrame(excluded, columns=["ticker", "date", "reason"])

