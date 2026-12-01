from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import (
    DASHBOARD_DATA_PATH,
    EXCLUSIONS_PATH,
    LM_PATH,
    MODEL_TABLE_PATH,
    OUTPUT_DIR,
    PROCESSED_DIR,
    REPORT_PATH,
    RESULTS_PATH,
    ROBUSTNESS_PATH,
    SAMPLE_PATH,
    SIGNALS_PATH,
    STRUX_PATH,
)
from earnings_signal.data import ensure_raw_data, select_analysis_sample
from earnings_signal.features import build_signal_frame
from earnings_signal.market import attach_market_outcomes
from earnings_signal.model import run_models
from earnings_signal.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the earnings-call NLP research pipeline")
    parser.add_argument("--skip-download", action="store_true", help="Require already-downloaded raw data")
    parser.add_argument("--refresh-prices", action="store_true", help="Refresh the cached adjusted-close panel")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.skip_download:
        missing = [path for path in (STRUX_PATH, LM_PATH) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing raw files with --skip-download: {missing}")
    else:
        ensure_raw_data()
    sample, data_exclusions = select_analysis_sample()
    sample.to_parquet(SAMPLE_PATH, index=False)
    signals = build_signal_frame(sample)
    panel, market_exclusions = attach_market_outcomes(signals, refresh_prices=args.refresh_prices)
    exclusions = pd.concat([data_exclusions, market_exclusions], ignore_index=True, sort=False)
    exclusions.to_csv(EXCLUSIONS_PATH, index=False)
    panel.to_csv(SIGNALS_PATH, index=False)
    results = run_models(panel)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    model_rows = results["coefficient_comparison"] + results["signal_screen"]
    pd.DataFrame(model_rows).to_csv(MODEL_TABLE_PATH, index=False)
    robustness_rows = results["outlier_sensitivity"] + results["leave_one_ticker_out"]
    pd.DataFrame(robustness_rows).to_csv(ROBUSTNESS_PATH, index=False)
    private_columns = {"participants", "prepared_remarks", "questions_and_answers"}
    public_columns = [column for column in panel.columns if column not in private_columns]
    dashboard = {
        "metadata": {
            "calls": len(panel),
            "companies": int(panel["ticker"].nunique()),
            "date_start": str(panel["date"].min()),
            "date_end": str(panel["date"].max()),
            "excluded_observations": len(exclusions),
            "last_analysis_date": pd.Timestamp.now(tz="UTC").date().isoformat(),
            "transcript_text_public": False,
            "sector_analysis_available": False,
            "sector_analysis_reason": "STRUX source used here does not include verified sector labels.",
        },
        "results": results,
        "calls": json.loads(panel[public_columns].to_json(orient="records")),
    }
    DASHBOARD_DATA_PATH.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(build_report(panel, results), encoding="utf-8")
    primary = results["univariate_hedge_model"]
    print(f"Completed: {len(panel)} calls / {panel['ticker'].nunique()} tickers")
    print(f"Coverage: {panel['date'].min()} to {panel['date'].max()}; excluded: {len(exclusions)}")
    print(f"Primary R^2: {primary['r_squared']:.4f}")
    print(f"Hedge coefficient p-value: {primary['p_values_hc3']['hedge_rate_per_1k']:.4f}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

