from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr


def _fit(frame: pd.DataFrame, features: list[str], target: str) -> tuple[Any, dict[str, Any]]:
    clean = frame[[target, *features]].replace([np.inf, -np.inf], np.nan).dropna()
    design = sm.add_constant(clean[features], has_constant="add")
    model = sm.OLS(clean[target], design).fit(cov_type="HC3")
    result = {
        "target": target,
        "features": features,
        "n_observations": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "coefficients": {key: float(value) for key, value in model.params.items()},
        "p_values_hc3": {key: float(value) for key, value in model.pvalues.items()},
        "confidence_intervals_95_hc3": {
            key: [float(low), float(high)]
            for key, (low, high) in model.conf_int(alpha=0.05).iterrows()
        },
    }
    return model, result


def run_models(frame: pd.DataFrame) -> dict[str, Any]:
    _, hedge_model = _fit(frame, ["hedge_rate_per_1k"], "drawdown_5d")
    _, controls_model = _fit(
        frame,
        ["hedge_rate_per_1k", "net_tone", "uncertainty_rate_per_1k", "qa_hedge_rate_per_1k"],
        "drawdown_5d",
    )
    rho, p_value = spearmanr(frame["hedge_rate_per_1k"], frame["drawdown_5d"], nan_policy="omit")
    return {
        "methodology": {
            "event_window": "Previous trading-day adjusted close to the next five trading sessions",
            "drawdown_definition": "Minimum cumulative adjusted-close return during the five-session window",
            "benchmark": "SPY; reported for abnormal returns but not used in the primary drawdown regression",
            "standard_errors": "HC3 heteroskedasticity-consistent",
            "interpretation": "Exploratory association, not a causal estimate or trading strategy",
        },
        "univariate_hedge_model": hedge_model,
        "multivariate_controls_model": controls_model,
        "spearman_hedge_vs_drawdown": {"rho": float(rho), "p_value": float(p_value)},
    }

