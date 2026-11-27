"""Daily ES futures calendar, labels and features for the Yahoo front-month series."""

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


def es_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Return the CME equity futures session dates, including shortened sessions."""
    sessions = mcal.get_calendar("CME_Equity").valid_days(start, end, tz=None)
    # CME closed equity futures early on the National Day of Mourning.
    mourning_session = pd.Timestamp("2025-01-09")
    if start <= mourning_session <= end:
        sessions = sessions.union([mourning_session])
    return sessions


def es_quarters(first_year: int, last_year: int) -> pd.DataFrame:
    """Return ES expirations and CME lead-month dates for the research period."""
    fridays = pd.date_range(
        f"{first_year}-01-01",
        f"{last_year}-12-31",
        freq=pd.offsets.WeekOfMonth(week=2, weekday=4),
    )
    fridays = fridays[fridays.month.isin([3, 6, 9, 12])]
    quarters = pd.DataFrame({"expiration": fridays})
    quarters.loc[fridays == pd.Timestamp("2026-06-19"), "expiration"] = pd.Timestamp(
        "2026-06-18"
    )
    quarters["cme_roll"] = fridays - pd.to_timedelta(
        np.where(fridays >= pd.Timestamp("2022-06-17"), 4, 8), unit="D"
    )
    return quarters


def prepare_es_daily(
    bars: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    expirations: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build consecutive-session labels and restart TA windows after every break."""
    data = bars.reindex(sessions).rename_axis("Date")
    data["is_expiration"] = sessions.isin(expirations)
    close = data["Close"].where(data["Close"].gt(0) & ~data["is_expiration"])
    observed = sessions[close.notna()]
    switch_positions = observed.searchsorted(expirations, side="right")
    switches = observed[switch_positions[switch_positions < len(observed)]]
    data["is_switch"] = sessions.isin(switches)

    new_segment = data["is_switch"] | close.isna() | close.shift().isna()
    segment = new_segment.cumsum()
    data["ret"] = np.log(close).groupby(segment).diff()
    data["next_session"] = sessions.to_series(index=data.index).shift(-1)
    data["ret_next"] = data["ret"].shift(-1)
    data["y"] = data["ret_next"].gt(0).astype("Int64").where(data["ret_next"].notna())

    clean_close = close.groupby(segment)
    for window in (5, 20):
        average = clean_close.transform(
            lambda values, window=window: values.rolling(window).mean()
        )
        data[f"close_over_sma_{window}"] = close / average - 1
        data[f"volatility_{window}"] = (
            data["ret"]
            .groupby(segment)
            .transform(lambda values, window=window: values.rolling(window).std())
        )
    return data
