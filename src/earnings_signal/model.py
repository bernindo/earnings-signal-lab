from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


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


def _coefficient_record(result: dict[str, Any], feature: str, specification: str) -> dict[str, Any]:
    low, high = result["confidence_intervals_95_hc3"][feature]
    return {
        "specification": specification,
        "target": result["target"],
        "feature": feature,
        "coefficient": result["coefficients"][feature],
        "ci_low": low,
        "ci_high": high,
        "p_value_hc3": result["p_values_hc3"][feature],
        "r_squared": result["r_squared"],
        "n_observations": result["n_observations"],
    }


def _leave_one_ticker_out(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if "ticker" not in frame:
        return []
    records = []
    for ticker in sorted(frame["ticker"].unique()):
        subset = frame.loc[~frame["ticker"].eq(ticker)]
        _, result = _fit(subset, ["hedge_rate_per_1k"], "drawdown_5d")
        record = _coefficient_record(result, "hedge_rate_per_1k", f"Exclude {ticker}")
        record["excluded_ticker"] = ticker
        records.append(record)
    return records


def _signal_screen(frame: pd.DataFrame) -> list[dict[str, Any]]:
    features = [
        "hedge_rate_per_1k", "positive_rate_per_1k", "negative_rate_per_1k",
        "uncertainty_rate_per_1k", "net_tone", "qa_hedge_rate_per_1k",
    ]
    targets = ["return_5d", "drawdown_5d", "abnormal_return_5d", "abnormal_drawdown_5d"]
    features = [feature for feature in features if feature in frame]
    targets = [target for target in targets if target in frame]
    records = []
    for target in targets:
        for feature in features:
            _, result = _fit(frame, [feature], target)
            records.append(_coefficient_record(result, feature, "Exploratory univariate"))
    adjusted = multipletests([record["p_value_hc3"] for record in records], method="fdr_bh")[1]
    for record, q_value in zip(records, adjusted):
        record["q_value_fdr_bh"] = float(q_value)
    return records


def _outlier_sensitivity(frame: pd.DataFrame) -> list[dict[str, Any]]:
    model, full = _fit(frame, ["hedge_rate_per_1k"], "drawdown_5d")
    influence = model.get_influence().cooks_distance[0]
    clean = frame[["hedge_rate_per_1k", "drawdown_5d"]].replace([np.inf, -np.inf], np.nan).dropna()
    cutoff = 4 / len(clean)
    without_influential = clean.loc[influence <= cutoff]
    _, removed = _fit(without_influential, ["hedge_rate_per_1k"], "drawdown_5d")
    winsorized = frame.copy()
    low, high = winsorized["drawdown_5d"].quantile([0.01, 0.99])
    winsorized["drawdown_5d"] = winsorized["drawdown_5d"].clip(low, high)
    _, winsor = _fit(winsorized, ["hedge_rate_per_1k"], "drawdown_5d")
    records = [
        _coefficient_record(full, "hedge_rate_per_1k", "Primary sample"),
        _coefficient_record(removed, "hedge_rate_per_1k", "Exclude Cook's D > 4/N"),
        _coefficient_record(winsor, "hedge_rate_per_1k", "Winsorize target at 1st/99th pct"),
    ]
    records[1]["observations_removed"] = int((influence > cutoff).sum())
    return records


def _influential_calls(frame: pd.DataFrame, limit: int = 12) -> list[dict[str, Any]]:
    if not {"ticker", "date"}.issubset(frame.columns):
        return []
    model, _ = _fit(frame, ["hedge_rate_per_1k"], "drawdown_5d")
    clean = frame[["ticker", "date", "hedge_rate_per_1k", "drawdown_5d"]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna().copy()
    clean["cooks_distance"] = model.get_influence().cooks_distance[0]
    return clean.nlargest(limit, "cooks_distance").to_dict(orient="records")


def _temporal_holdout(frame: pd.DataFrame) -> dict[str, Any]:
    if "date" not in frame:
        return {"method": "Not run: date column unavailable in supplied frame", "status": "not_run"}
    ordered = frame.sort_values(["date", "ticker"]).reset_index(drop=True)
    split = int(len(ordered) * 0.7)
    train, test = ordered.iloc[:split], ordered.iloc[split:]
    model, train_result = _fit(train, ["hedge_rate_per_1k"], "drawdown_5d")
    design = sm.add_constant(test[["hedge_rate_per_1k"]], has_constant="add")
    prediction = model.predict(design)
    errors = test["drawdown_5d"] - prediction
    denominator = ((test["drawdown_5d"] - test["drawdown_5d"].mean()) ** 2).sum()
    return {
        "method": "Chronological 70/30 split; exploratory stability check, not strategy backtest",
        "train_end": str(train["date"].max()),
        "test_start": str(test["date"].min()),
        "n_train": len(train),
        "n_test": len(test),
        "train_coefficient": train_result["coefficients"]["hedge_rate_per_1k"],
        "test_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "test_r_squared": float(1 - (errors ** 2).sum() / denominator) if denominator else None,
    }


def run_models(frame: pd.DataFrame) -> dict[str, Any]:
    _, hedge_model = _fit(frame, ["hedge_rate_per_1k"], "drawdown_5d")
    _, controls_model = _fit(
        frame,
        ["hedge_rate_per_1k", "net_tone", "uncertainty_rate_per_1k", "qa_hedge_rate_per_1k"],
        "drawdown_5d",
    )
    rho, p_value = spearmanr(frame["hedge_rate_per_1k"], frame["drawdown_5d"], nan_policy="omit")
    coefficient_comparison = [
        _coefficient_record(hedge_model, "hedge_rate_per_1k", "Primary: hedge only"),
        _coefficient_record(controls_model, "hedge_rate_per_1k", "Controls: tone, uncertainty, Q&A hedge"),
    ]
    yearly = []
    if "date" in frame:
        dated = frame.assign(year=pd.to_datetime(frame["date"]).dt.year)
        for year, group in dated.groupby("year"):
            if len(group) >= 30:
                _, result = _fit(group, ["hedge_rate_per_1k"], "drawdown_5d")
                record = _coefficient_record(result, "hedge_rate_per_1k", str(year))
                record["year"] = int(year)
                yearly.append(record)
    prepared_vs_qa = {"status": "not_run", "reason": "Prepared/Q&A section rates unavailable"}
    if {"prepared_hedge_rate_per_1k", "qa_hedge_rate_per_1k"}.issubset(frame.columns):
        prepared_vs_qa = {
            "n_observations": len(frame),
            "mean_prepared_hedge_rate_per_1k": float(frame["prepared_hedge_rate_per_1k"].mean()),
            "mean_qa_hedge_rate_per_1k": float(frame["qa_hedge_rate_per_1k"].mean()),
            "median_within_call_difference_qa_minus_prepared": float(
                (frame["qa_hedge_rate_per_1k"] - frame["prepared_hedge_rate_per_1k"]).median()
            ),
        }
    return {
        "methodology": {
            "event_window": "Previous trading-day adjusted close to the next five trading sessions",
            "drawdown_definition": "Minimum cumulative adjusted-close return during the five-session window",
            "benchmark": "SPY; reported for abnormal returns but not used in the primary drawdown regression",
            "standard_errors": "HC3 heteroskedasticity-consistent",
            "interpretation": "Exploratory association, not a causal estimate or trading strategy",
            "primary_specification": "HC3 OLS of five-session drawdown on hedge terms per 1,000 words",
            "multiple_testing": "Benjamini-Hochberg FDR across the exploratory signal screen",
        },
        "univariate_hedge_model": hedge_model,
        "multivariate_controls_model": controls_model,
        "spearman_hedge_vs_drawdown": {"rho": float(rho), "p_value": float(p_value)},
        "coefficient_comparison": coefficient_comparison,
        "signal_screen": _signal_screen(frame),
        "leave_one_ticker_out": _leave_one_ticker_out(frame),
        "outlier_sensitivity": _outlier_sensitivity(frame),
        "influential_calls": _influential_calls(frame),
        "prepared_vs_qa": prepared_vs_qa,
        "yearly_estimates": yearly,
        "temporal_holdout": _temporal_holdout(frame),
    }

