from __future__ import annotations

from datetime import timedelta
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


def download_prices(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    symbols = sorted(set(tickers) | {"SPY"})
    series = []
    for symbol in symbols:
        data = yf.download(
            symbol,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if data.empty:
            raise RuntimeError(f"No market prices returned for {symbol}")
        close_column = data["Close"]
        if isinstance(close_column, pd.DataFrame):
            close_column = close_column.iloc[:, 0]
        series.append(close_column.rename(symbol))
    close = pd.concat(series, axis=1)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index().dropna(how="all")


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


def attach_market_outcomes(signals: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(signals["date"])
    start = (dates.min() - timedelta(days=14)).date().isoformat()
    end = (dates.max() + timedelta(days=30)).date().isoformat()
    close = download_prices(signals["ticker"].unique(), start, end)
    outcomes = [event_outcome(close, row.ticker, row.date) for row in signals.itertuples()]
    return pd.concat([signals.reset_index(drop=True), pd.DataFrame(outcomes)], axis=1)

