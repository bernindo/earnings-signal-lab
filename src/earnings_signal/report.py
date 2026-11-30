from __future__ import annotations

from typing import Any

import pandas as pd


def _pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def build_report(frame: pd.DataFrame, results: dict[str, Any]) -> str:
    primary = results["univariate_hedge_model"]
    controlled = results["multivariate_controls_model"]
    coefficient = primary["coefficients"]["hedge_rate_per_1k"]
    p_value = primary["p_values_hc3"]["hedge_rate_per_1k"]
    ci = primary["confidence_intervals_95_hc3"]["hedge_rate_per_1k"]
    significant = p_value < 0.05
    verdict = "statistically significant at the 5% level" if significant else "not statistically significant at the 5% level"

    return f"""# Earnings Signal Lab — Research Report

## Executive result

The sample contains **{len(frame)} earnings calls across {frame['ticker'].nunique()} tickers**. In the prespecified
univariate regression, one additional hedge-word occurrence per 1,000 words is associated with a
**{_pct(coefficient)}** change in the five-session drawdown. The estimate is **{verdict}**
(HC3 p-value **{p_value:.3f}**, 95% CI **[{_pct(ci[0])}, {_pct(ci[1])}]**, R² **{primary['r_squared']:.3f}**).

This is an exploratory association, not evidence of causality and not a validated trading signal.

## Dataset

- Transcript source: STRUX Transcripts training split, distributed on Hugging Face.
- Sample rule: latest four available calls for each of ten prespecified, densely covered US tickers.
- Calls: {len(frame)}; tickers: {frame['ticker'].nunique()}; dates: {frame['date'].min()} to {frame['date'].max()}.
- Market data: adjusted daily closes from Yahoo Finance via `yfinance`; SPY is the benchmark.
- No full transcript text is redistributed in the processed output.

## Features

Language is tokenized deterministically. Financial positive, negative, uncertainty, modal, and constraining
features use the **Loughran–McDonald 1993–2025 Master Dictionary**. The targeted hedge feature counts exact
occurrences of: challenging, headwinds, softness, uncertainty, cautious, normalization, elongated, mixed,
choppy, and transitory. Counts are normalized per 1,000 words.

## Models

| Specification | N | R² | Adjusted R² |
|---|---:|---:|---:|
| Hedge frequency only | {primary['n_observations']} | {primary['r_squared']:.3f} | {primary['adjusted_r_squared']:.3f} |
| Hedge + tone, uncertainty and Q&A hedge controls | {controlled['n_observations']} | {controlled['r_squared']:.3f} | {controlled['adjusted_r_squared']:.3f} |

The primary target is the lowest cumulative adjusted-close return from the trading-day close before the call
through the next five trading sessions. Standard errors are HC3 heteroskedasticity-consistent. Spearman's rho
is **{results['spearman_hedge_vs_drawdown']['rho']:.3f}** (p-value **{results['spearman_hedge_vs_drawdown']['p_value']:.3f}**).

## Limitations

- Forty observations provide low statistical power and make estimates sensitive to individual calls.
- Transcript timing is aligned by date, without reliable before-open/after-close metadata.
- The selected firms are not a random or sector-balanced market sample.
- Lexicon counts do not understand negation or context; Claude analysis is an optional qualitative layer,
  not used to manufacture the reported regression result.
- Results should be re-estimated on a larger, point-in-time panel before any investment use.

## CV wording supported by this run

Built a reproducible Python NLP pipeline covering {len(frame)} earnings calls across {frame['ticker'].nunique()}
US equities, engineering Loughran–McDonald sentiment and Q&A language features, joining five-day market
outcomes, and evaluating hedge-language signals with HC3-robust regressions and an interactive dashboard.
"""

