import pandas as pd

from earnings_signal.market import event_outcome


def test_event_window_uses_previous_session_as_baseline():
    dates = pd.bdate_range("2024-01-01", periods=8)
    close = pd.DataFrame({
        "TEST": [100, 101, 99, 98, 103, 104, 105, 106],
        "SPY": [100, 100, 100, 100, 100, 100, 100, 100],
    }, index=dates)
    result = event_outcome(close, "TEST", dates[2].date().isoformat(), horizon=5)
    assert result["baseline_date"] == dates[1].date().isoformat()
    assert round(result["drawdown_5d"], 6) == round(98 / 101 - 1, 6)
    assert round(result["return_5d"], 6) == round(105 / 101 - 1, 6)
    assert round(result["abnormal_return_5d"], 6) == round(105 / 101 - 1, 6)
    assert round(result["abnormal_drawdown_5d"], 6) == round(98 / 101 - 1, 6)


def test_drawdown_is_never_positive():
    dates = pd.bdate_range("2024-01-01", periods=8)
    close = pd.DataFrame({
        "TEST": [100, 101, 102, 103, 104, 105, 106, 107],
        "SPY": [100, 100, 100, 100, 100, 100, 100, 100],
    }, index=dates)
    result = event_outcome(close, "TEST", dates[2].date().isoformat(), horizon=5)
    assert result["drawdown_5d"] == 0.0

