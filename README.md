# Earnings Signal Lab

A reproducible research project that measures financial-language signals in earnings-call transcripts and
tests their association with five-session post-call stock outcomes. The project is designed as an honest,
auditable portfolio piece: it reports the result the data produces, including non-significant findings.

## What it does

1. Selects 40 calls across 10 US tickers from the STRUX transcript dataset.
2. Extracts deterministic Loughran–McDonald financial-language features and a prespecified hedge-word signal.
3. Joins each call to adjusted daily prices and SPY using a documented five-session event window.
4. Fits OLS models with HC3 robust standard errors and reports coefficients, confidence intervals and p-values.
5. Generates a research report and an interactive Streamlit dashboard.
6. Includes a static, responsive dashboard for Vercel deployment.
7. Exposes an optional Claude API adapter for qualitative transcript review; Claude is not required for the
   quantitative result and API usage is never claimed unless a key is configured and the call is executed.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py
.venv/bin/streamlit run app.py
```

The Streamlit dashboard runs locally at `http://localhost:8501`. The repository root also contains a static
`index.html` that reads the same processed data and model output, providing a deployment-ready version for Vercel.

The pipeline downloads the public raw inputs when missing. Generated outputs:

- `data/processed/signals.csv` — one row per call, with NLP features and market outcomes;
- `outputs/model_results.json` — machine-readable model estimates;
- `outputs/research_report.md` — methodology, findings, limitations, and evidence-supported CV wording.

## Optional Claude analysis

Copy `.env.example` to `.env`, add `ANTHROPIC_API_KEY`, and import
`earnings_signal.claude.analyze_with_claude`. The adapter defaults to `claude-sonnet-5`, returns structured
JSON, and fails clearly if no key is present. The statistical pipeline remains deterministic and key-free.

## Data and licensing

- Transcripts: [STRUX Transcripts](https://huggingface.co/datasets/BUILDERlym/STRUX-Transcripts), training
  split. Review the dataset card and source terms before redistributing transcript text.
- Financial lexicon: [Loughran–McDonald Master Dictionary 1993–2025](https://sraf.nd.edu/loughranmcdonald-master-dictionary/),
  free for academic research; commercial use requires permission from its authors.
- Prices: Yahoo Finance, accessed through `yfinance` for reproducible research. Availability and adjustment
  methodology can change.

Raw data and the virtual environment are excluded from Git. Processed outputs do not contain full transcript text.

## Methodological limits

This is a small, selected sample, not a production trading model. Call dates do not include reliable
before-open/after-close metadata, lexical counts ignore context, and statistical significance does not prove
causality. The dashboard explicitly preserves those limitations.

