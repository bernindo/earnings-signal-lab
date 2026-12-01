import numpy as np
import pandas as pd
import json

from earnings_signal.model import run_models


def test_models_return_expected_schema():
    x = np.linspace(0.1, 4.0, 40)
    frame = pd.DataFrame({
        "hedge_rate_per_1k": x,
        "net_tone": np.linspace(-0.2, 0.3, 40),
        "uncertainty_rate_per_1k": np.linspace(1, 3, 40),
        "qa_hedge_rate_per_1k": np.linspace(0.2, 2.0, 40),
        "drawdown_5d": -0.01 * x + np.sin(x) * 0.001,
    })
    results = run_models(frame)
    assert results["univariate_hedge_model"]["n_observations"] == 40
    assert "r_squared" in results["multivariate_controls_model"]


def test_full_model_outputs_are_serializable_and_adjust_multiple_tests():
    n = 120
    x = np.linspace(0.1, 4.0, n)
    frame = pd.DataFrame({
        "ticker": np.resize(["A", "B", "C", "D"], n),
        "date": pd.date_range("2018-01-01", periods=n, freq="20D").astype(str),
        "hedge_rate_per_1k": x,
        "positive_rate_per_1k": 2 + np.sin(x),
        "negative_rate_per_1k": 3 + np.cos(x),
        "uncertainty_rate_per_1k": 1 + x / 5,
        "net_tone": np.sin(x) / 5,
        "qa_hedge_rate_per_1k": x / 2,
        "prepared_hedge_rate_per_1k": x / 3,
        "return_5d": np.sin(np.arange(n)) / 20,
        "drawdown_5d": -np.abs(np.sin(np.arange(n)) / 20),
        "abnormal_return_5d": np.cos(np.arange(n)) / 20,
        "abnormal_drawdown_5d": -np.abs(np.cos(np.arange(n)) / 20),
    })
    results = run_models(frame)
    assert len(results["signal_screen"]) == 24
    assert all(0 <= row["q_value_fdr_bh"] <= 1 for row in results["signal_screen"])
    assert len(results["leave_one_ticker_out"]) == 4
    assert results["univariate_hedge_model"]["confidence_intervals_95_hc3"]["hedge_rate_per_1k"][0] < results["univariate_hedge_model"]["confidence_intervals_95_hc3"]["hedge_rate_per_1k"][1]
    json.dumps(results)

