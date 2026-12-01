from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

STRUX_PATH = RAW_DIR / "strux_train.parquet"
LM_PATH = RAW_DIR / "Loughran-McDonald_MasterDictionary_1993-2025.csv"
SAMPLE_PATH = PROCESSED_DIR / "analysis_sample.parquet"
SIGNALS_PATH = PROCESSED_DIR / "signals.csv"
MARKET_CACHE_PATH = PROCESSED_DIR / "market_prices.parquet"
EXCLUSIONS_PATH = OUTPUT_DIR / "excluded_observations.csv"
MODEL_TABLE_PATH = OUTPUT_DIR / "model_comparison.csv"
ROBUSTNESS_PATH = OUTPUT_DIR / "robustness_checks.csv"
DASHBOARD_DATA_PATH = OUTPUT_DIR / "dashboard_data.json"
RESULTS_PATH = OUTPUT_DIR / "model_results.json"
REPORT_PATH = OUTPUT_DIR / "research_report.md"

TRANSCRIPTS_URL = (
    "https://huggingface.co/datasets/BUILDERlym/STRUX-Transcripts/resolve/"
    "main/data/train-00000-of-00001.parquet"
)
LM_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF&export=download&confirm=t"
)

HEDGE_WORDS = {
    "challenging",
    "headwinds",
    "softness",
    "uncertainty",
    "cautious",
    "normalization",
    "elongated",
    "mixed",
    "choppy",
    "transitory",
}

