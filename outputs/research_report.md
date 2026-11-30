# Earnings Signal Lab — Research Report

## Executive result

The sample contains **40 earnings calls across 10 tickers**. In the prespecified
univariate regression, one additional hedge-word occurrence per 1,000 words is associated with a
**-0.23%** change in the five-session drawdown. The estimate is **not statistically significant at the 5% level**
(HC3 p-value **0.838**, 95% CI **[-2.40%, 1.94%]**, R² **0.001**).

This is an exploratory association, not evidence of causality and not a validated trading signal.

## Dataset

- Transcript source: STRUX Transcripts training split, distributed on Hugging Face.
- Sample rule: latest four available calls for each of ten prespecified, densely covered US tickers.
- Calls: 40; tickers: 10; dates: 2023-01-31 to 2023-12-07.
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
| Hedge frequency only | 40 | 0.001 | -0.025 |
| Hedge + tone, uncertainty and Q&A hedge controls | 40 | 0.038 | -0.072 |

The primary target is the lowest cumulative adjusted-close return from the trading-day close before the call
through the next five trading sessions. Standard errors are HC3 heteroskedasticity-consistent. Spearman's rho
is **-0.026** (p-value **0.872**).

## Limitations

- Forty observations provide low statistical power and make estimates sensitive to individual calls.
- Transcript timing is aligned by date, without reliable before-open/after-close metadata.
- The selected firms are not a random or sector-balanced market sample.
- Lexicon counts do not understand negation or context; Claude analysis is an optional qualitative layer,
  not used to manufacture the reported regression result.
- Results should be re-estimated on a larger, point-in-time panel before any investment use.

## CV wording supported by this run

Built a reproducible Python NLP pipeline covering 40 earnings calls across 10
US equities, engineering Loughran–McDonald sentiment and Q&A language features, joining five-day market
outcomes, and evaluating hedge-language signals with HC3-robust regressions and an interactive dashboard.
