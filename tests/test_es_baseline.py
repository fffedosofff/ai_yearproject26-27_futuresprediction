import numpy as np
import pandas as pd
import pytest

from futures_news_ta.es_baseline import (
    apply_costs,
    evaluation_metrics,
    evaluation_sample,
    walk_forward,
)


def test_execution_uses_exact_next_session_before_filtering_ta_features() -> None:
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    prices = pd.DataFrame(
        {
            "next_session": [dates[1], dates[2], pd.NaT],
            "y": [1, 0, np.nan],
            "ret": [0.01, 0.02, -0.01],
            "close_over_sma_5": [0.01, np.nan, 0.01],
            "volatility_5": [0.02, np.nan, 0.02],
            "Open": [90, 100, 200],
            "Close": [100, 110, 190],
        },
        index=dates,
    )

    sample = evaluation_sample(prices)

    assert sample.index.tolist() == [dates[0]]
    assert sample.iloc[0]["entry_open"] == 100
    assert sample.iloc[0]["exit_close"] == 110


def test_walk_forward_excludes_outcomes_that_cross_year_boundaries() -> None:
    dates = pd.to_datetime(
        [
            "2018-12-26",
            "2018-12-27",
            "2018-12-31",
            "2019-01-02",
            "2019-01-03",
            "2019-12-31",
        ]
    )
    sample = pd.DataFrame(
        {
            "y": [0, 1, 0, 1, 0, 0],
            "next_session": pd.to_datetime(
                [
                    "2018-12-27",
                    "2018-12-28",
                    "2019-01-02",
                    "2019-01-03",
                    "2019-01-04",
                    "2020-01-02",
                ]
            ),
        },
        index=dates,
    )

    [(year, train, test)] = list(walk_forward(sample, 2019, 2019))

    assert year == 2019
    assert train.index.tolist() == list(dates[:2])
    assert test.index.tolist() == list(dates[3:5])


def test_trade_costs_include_short_positions_and_exclude_flat_sessions() -> None:
    predictions = pd.DataFrame(
        {
            "next_session": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]),
            "entry_open": [5000, 5000, 5000],
            "exit_close": [4999, 4999, 5001],
            "position": [1, -1, 0],
            "y": [0, 1, 0],
            "prediction": [1, 0, 0],
            "score": [0.5, -0.5, 0.0],
        }
    )

    results = apply_costs(predictions, round_trip_usd=30)
    metrics = evaluation_metrics(results)

    assert results["net_pnl_usd"].tolist() == [-80, 20, 0]
    assert metrics["trades"] == 2
    assert metrics["max_drawdown_usd"] == 80
    assert metrics["net_bps_per_session"] == pytest.approx(-0.8)
