import pandas as pd

from earnings_signal.features import extract_features, flatten_qa, tokenize


def test_tokenize_and_exact_hedge_count():
    row = pd.Series({
        "ticker": "TEST",
        "date": "2024-01-01",
        "prepared_remarks": ["Demand was challenging amid headwinds. Challenges were manageable."],
        "questions_and_answers": [{"name": "CEO", "speech": ["We remain cautious."]}],
    })
    lexicon = {
        "positive": {"manageable"}, "negative": set(), "uncertainty": set(),
        "litigious": set(), "strong_modal": set(), "weak_modal": set(), "constraining": set(),
    }
    result = extract_features(row, lexicon)
    assert result["hedge_word_count"] == 3
    assert result["prepared_hedge_count"] == 2
    assert result["qa_hedge_count"] == 1
    assert result["hedge_rate_per_1k"] == 1000 * 3 / result["word_count"]
    assert result["hedge_terms"] == "cautious=1; challenging=1; headwinds=1"
    assert "challenges" in tokenize("Challenges")


def test_flatten_qa_keeps_speaker_and_speech():
    text = flatten_qa([{"name": "Analyst", "speech": ["First question", "Follow-up"]}])
    assert text == "Analyst: First question Follow-up"

