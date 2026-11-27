import pandas as pd
import pytest

from futures_news_ta.es_news import news_evaluation_sample, predict_news_fold


def test_news_sample_excludes_incomplete_windows_and_rejects_label_mismatches() -> None:
    dates = pd.date_range("2026-01-05", periods=2)
    market = pd.DataFrame(
        {"y": [1, 0], "next_session": dates + pd.Timedelta(days=1)}, index=dates
    )
    news = (
        market.rename_axis("session")
        .reset_index()
        .assign(
            ready_for_comparison=[True, False],
            news_complete=[True, False],
            headlines=["Fed holds rates", None],
        )
    )

    sample = news_evaluation_sample(market, news)

    assert sample.index.tolist() == [dates[0]]
    assert sample.iloc[0]["headlines"] == "Fed holds rates"
    news.loc[0, "y"] = 0
    with pytest.raises(ValueError, match="disagree"):
        news_evaluation_sample(market, news)


def test_test_only_words_do_not_change_fitted_tfidf_features() -> None:
    dates = pd.date_range("2026-01-05", periods=6)
    sample = pd.DataFrame(
        {
            "headlines": [
                "fed cuts rates",
                "fed cuts rates",
                "fed holds rates",
                "fed holds rates",
                "fed cuts rates",
                "fed holds rates",
            ],
            "next_session": dates + pd.Timedelta(days=1),
            "y": [1, 1, 0, 0, 1, 0],
            "entry_open": [5000] * 6,
            "exit_close": [5005] * 6,
            "ret": [0.01, 0.02, -0.01, -0.02, 0.01, -0.01],
            "close_over_sma_5": [0.0] * 6,
            "volatility_5": [0.01] * 6,
        },
        index=dates,
    )
    train, test = sample.iloc[:4], sample.iloc[4:]
    changed_test = test.assign(headlines=test["headlines"] + " unseen unseen")

    original = predict_news_fold(train, test, ("tfidf",))
    with_unseen_terms = predict_news_fold(train, changed_test, ("tfidf",))

    pd.testing.assert_frame_equal(original, with_unseen_terms)
    assert original.groupby("signal_date")["model"].nunique().eq(5).all()
