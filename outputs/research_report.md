# Earnings Signal Lab — Research Report

## Executive finding

The deterministic analysis sample contains **1078 earnings calls across 56 tickers**
from **2017-02-22 to 2023-12-20**. In the prespecified univariate regression, one additional
hedge term per 1,000 words is associated with a **-0.63%** change in five-session drawdown. The
estimate is **not statistically significant at the 5% level** (HC3 p-value **0.066**, 95% CI **[-1.31%, 0.04%]**, R²
**0.004**). Spearman's rho is **-0.044** (p = **0.146**).

The estimate describes an exploratory association. It is not a causal result, a validated forecast, or a
trading strategy.

## Sample and reproducibility

- Transcript source: STRUX Transcripts training split, distributed on Hugging Face.
- Selection rule: every row with a ticker, valid date, non-empty transcript content, and unique ticker/date pair.
  The rule is deterministic and does not use market outcomes.
- Coverage: 1078 calls, 56 tickers, 2017-02-22 to 2023-12-20.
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
| Prespecified hedge-only model | 1078 | -0.63% | [-1.31%, 0.04%] | 0.066 | 0.004 |
| Hedge + tone, uncertainty, Q&A hedge | 1078 | -1.54% | [-2.73%, -0.35%] | 0.011 | 0.013 |

Exploratory screens compare six language signals with absolute and SPY-relative returns and drawdowns. Their
p-values are adjusted together with Benjamini–Hochberg false-discovery-rate correction. Leave-one-ticker-out,
Cook's-distance, winsorized-target, year-level, and prepared-versus-Q&A results are stored in machine-readable
outputs and shown in the dashboard.

The chronological 70/30 stability check uses 754 training and 324 test calls.
Its test R² is **-0.005** and RMSE is **3.92%**. This is a model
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
