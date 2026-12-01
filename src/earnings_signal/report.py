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
    rho = results["spearman_hedge_vs_drawdown"]
    holdout = results["temporal_holdout"]
    significant = p_value < 0.05
    verdict = "statistically significant at the 5% level" if significant else "not statistically significant at the 5% level"

    return f"""# Earnings Signal Lab — Research Report

## Executive finding

The deterministic analysis sample contains **{len(frame)} earnings calls across {frame['ticker'].nunique()} tickers**
from **{frame['date'].min()} to {frame['date'].max()}**. In the prespecified univariate regression, one additional
hedge term per 1,000 words is associated with a **{_pct(coefficient)}** change in five-session drawdown. The
estimate is **{verdict}** (HC3 p-value **{p_value:.3f}**, 95% CI **[{_pct(ci[0])}, {_pct(ci[1])}]**, R²
**{primary['r_squared']:.3f}**). Spearman's rho is **{rho['rho']:.3f}** (p = **{rho['p_value']:.3f}**).

The estimate describes an exploratory association. It is not a causal result, a validated forecast, or a
trading strategy.

## Sample and reproducibility

- Transcript source: STRUX Transcripts training split, distributed on Hugging Face.
- Selection rule: every row with a ticker, valid date, non-empty transcript content, and unique ticker/date pair.
  The rule is deterministic and does not use market outcomes.
- Coverage: {len(frame)} calls, {frame['ticker'].nunique()} tickers, {frame['date'].min()} to {frame['date'].max()}.
- Sector analysis is not reported because the source table used here does not contain verified sector labels.
- Market data: adjusted daily closes from Yahoo Finance through `yfinance`; SPY is the benchmark.
- Full transcript text is kept out of public processed outputs. The public explorer uses counts and matched terms.

## Features and event window

Financial positive, negative, uncertainty, modal, and constraining features use the Loughran–McDonald
1993–2025 Master Dictionary. Hedge terms are exact matches to the prespecified list in `config.py`. Rates are
normalized per 1,000 words for the full call and, separately, for prepared remarks and Q&A.

The baseline is the adjusted close of the trading session before the call date. Five-session return is the
change from that baseline to the fifth subsequent session. Drawdown is the minimum cumulative return across
those five sessions, capped at zero. Abnormal return and abnormal drawdown subtract the contemporaneous SPY
path. Because STRUX does not provide reliable before-open/after-close timestamps, this date alignment can
misclassify the information window for some calls.

## Models and robustness

| Specification | N | Hedge coefficient | 95% HC3 CI | p-value | R² |
|---|---:|---:|---:|---:|---:|
| Prespecified hedge-only model | {primary['n_observations']} | {_pct(coefficient)} | [{_pct(ci[0])}, {_pct(ci[1])}] | {p_value:.3f} | {primary['r_squared']:.3f} |
| Hedge + tone, uncertainty, Q&A hedge | {controlled['n_observations']} | {_pct(controlled['coefficients']['hedge_rate_per_1k'])} | [{_pct(controlled['confidence_intervals_95_hc3']['hedge_rate_per_1k'][0])}, {_pct(controlled['confidence_intervals_95_hc3']['hedge_rate_per_1k'][1])}] | {controlled['p_values_hc3']['hedge_rate_per_1k']:.3f} | {controlled['r_squared']:.3f} |

Exploratory screens compare six language signals with absolute and SPY-relative returns and drawdowns. Their
p-values are adjusted together with Benjamini–Hochberg false-discovery-rate correction. Leave-one-ticker-out,
Cook's-distance, winsorized-target, year-level, and prepared-versus-Q&A results are stored in machine-readable
outputs and shown in the dashboard.

The chronological 70/30 stability check uses {holdout['n_train']} training and {holdout['n_test']} test calls.
Its test R² is **{holdout['test_r_squared']:.3f}** and RMSE is **{_pct(holdout['test_rmse'])}**. This is a model
stability diagnostic, not a backtest with tradable timestamps or costs.

## What the result means

The data estimate the average association between exact hedge-term frequency and the defined five-session
drawdown in this STRUX sample. A confidence interval spanning zero means the sample does not isolate a clear
directional relationship. This does not show that language never contains information; the result may reflect
a weak signal, measurement noise, heterogeneous firms, timing ambiguity, or lexical features that miss context.
A stronger next experiment would use licensed point-in-time transcripts with precise release timestamps,
pre-registered features, and a genuinely held-out later period.

## Limitations

- STRUX is a convenience dataset, not a complete point-in-time universe; coverage varies by ticker and year.
- Transcript timestamps are dates rather than verified publication times.
- Sector labels are unavailable in the source used here and are therefore not inferred.
- Lexicon counts do not resolve negation, speaker intent, or boilerplate.
- Yahoo Finance data can be revised or become unavailable; the cached adjusted-close panel supports reruns.
- Multiple comparisons are exploratory even after FDR correction.
- Loughran–McDonald dictionary terms require separate permission for commercial use.
- Claude remains an optional local adapter and was not used for these quantitative results.
"""
