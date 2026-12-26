import numpy as np
import pandas as pd
import pytest

from futures_news_ta.es import es_quarters, es_sessions, prepare_es_daily


def test_es_quarters_handles_2022_roll_change_and_2026_juneteenth() -> None:
    quarters = es_quarters(2022, 2026).set_index("expiration")

    assert quarters.loc["2022-03-18", "cme_roll"] == pd.Timestamp("2022-03-10")
    assert quarters.loc["2022-06-17", "cme_roll"] == pd.Timestamp("2022-06-13")
    assert quarters.loc["2026-06-18", "cme_roll"] == pd.Timestamp("2026-06-15")
    assert pd.Timestamp("2026-06-19") not in quarters.index
    assert pd.Timestamp("2025-01-09") in es_sessions(
        pd.Timestamp("2025-01-08"), pd.Timestamp("2025-01-10")
    )


def test_es_daily_does_not_bridge_soq_roll_or_missing_bar() -> None:
    sessions = es_sessions(pd.Timestamp("2026-09-17"), pd.Timestamp("2026-10-14"))
    expiration = pd.Timestamp("2026-09-18")
    roll = pd.Timestamp("2026-09-21")
    missing = pd.Timestamp("2026-09-28")
    close = pd.Series(np.arange(len(sessions), dtype=float) + 200, index=sessions)
    close.loc["2026-09-17"] = 100
    close.loc[expiration] = 25
    bars = close.drop(missing).to_frame("Close")

    data = prepare_es_daily(bars, sessions, pd.DatetimeIndex([expiration]))

    assert data.loc[expiration, "is_expiration"]
    assert data.loc[roll, "is_switch"]
    assert pd.isna(data.loc["2026-09-17", "y"])
    assert pd.isna(data.loc[expiration, "y"])
    assert pd.isna(data.loc[roll, "ret"])
    assert data.loc[roll, "y"] == 1
    assert data.loc["2026-09-25", "close_over_sma_5"] == pytest.approx(
        close.loc["2026-09-25"]
        / close.iloc[close.index.slice_indexer(roll, "2026-09-25")].mean()
        - 1
    )
    assert data.loc["2026-09-25", "next_session"] == missing
    assert pd.isna(data.loc["2026-09-25", "y"])
    assert pd.isna(data.loc["2026-09-29", "ret"])
    assert pd.isna(data.loc["2026-09-29", "close_over_sma_5"])
    assert pd.isna(data["y"].iloc[-1])
