import pandas as pd

from earnings_signal.data import select_analysis_sample


def test_deterministic_selection_and_exclusion_reasons(tmp_path):
    rows = pd.DataFrame([
        {"ticker": "bbb", "date": "2023-02-01", "prepared_remarks": ["text"], "questions_and_answers": []},
        {"ticker": "AAA", "date": "2023-01-01", "prepared_remarks": ["text"], "questions_and_answers": []},
        {"ticker": "AAA", "date": "2023-01-01", "prepared_remarks": ["duplicate"], "questions_and_answers": []},
        {"ticker": "CCC", "date": "bad", "prepared_remarks": ["text"], "questions_and_answers": []},
        {"ticker": "DDD", "date": "2023-01-01", "prepared_remarks": [], "questions_and_answers": []},
    ])
    path = tmp_path / "sample.parquet"
    rows.to_parquet(path)
    sample, excluded = select_analysis_sample(path)
    assert sample["ticker"].tolist() == ["AAA", "BBB"]
    assert sorted(excluded["reason"].tolist()) == ["duplicate_ticker_date", "empty_transcript", "invalid_date"]
