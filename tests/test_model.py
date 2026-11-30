import numpy as np
import pandas as pd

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

