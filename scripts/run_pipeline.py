from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import (
    LM_PATH,
    OUTPUT_DIR,
    PROCESSED_DIR,
    REPORT_PATH,
    RESULTS_PATH,
    SAMPLE_PATH,
    SIGNALS_PATH,
    STRUX_PATH,
)
from earnings_signal.data import ensure_raw_data, select_balanced_sample
from earnings_signal.features import build_signal_frame
from earnings_signal.market import attach_market_outcomes
from earnings_signal.model import run_models
from earnings_signal.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the earnings-call NLP research pipeline")
    parser.add_argument("--skip-download", action="store_true", help="Require already-downloaded raw data")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.skip_download:
        missing = [path for path in (STRUX_PATH, LM_PATH) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing raw files with --skip-download: {missing}")
    else:
        ensure_raw_data()
    sample = select_balanced_sample()
    sample.to_parquet(SAMPLE_PATH, index=False)
    signals = build_signal_frame(sample)
    panel = attach_market_outcomes(signals)
    panel.to_csv(SIGNALS_PATH, index=False)
    results = run_models(panel)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(build_report(panel, results), encoding="utf-8")
    primary = results["univariate_hedge_model"]
    print(f"Completed: {len(panel)} calls / {panel['ticker'].nunique()} tickers")
    print(f"Primary R^2: {primary['r_squared']:.4f}")
    print(f"Hedge coefficient p-value: {primary['p_values_hc3']['hedge_rate_per_1k']:.4f}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

