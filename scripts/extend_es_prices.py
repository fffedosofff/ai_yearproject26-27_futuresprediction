"""Append Yahoo bars to a frozen ES snapshot and recompute session labels."""

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

from futures_news_ta.es import es_quarters, es_sessions, prepare_es_daily

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/02_intermediate/es_daily_target.csv"
OUTPUT = ROOT / "data/02_intermediate/es_daily_extended.csv"
BAR_COLUMNS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]


def extend_prices(base: Path, output: Path, end: str) -> None:
    prices = pd.read_csv(base, parse_dates=["Date"]).set_index("Date").sort_index()
    last_observed = prices["Close"].last_valid_index()
    if not prices.index.is_unique or last_observed is None:
        raise ValueError("Expected a unique ES snapshot with observed prices")
    start = last_observed + pd.Timedelta(days=1)
    if pd.Timestamp(end) < start:
        raise ValueError("End date must be after the last observed bar")
    bars = yf.download(
        "ES=F",
        start=start.date(),
        end=(pd.Timestamp(end) + pd.Timedelta(days=1)).date(),
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
        multi_level_index=False,
    )
    if bars.empty:
        raise ValueError("Yahoo Finance returned no new ES bars")
    bars.index = pd.to_datetime(bars.index).tz_localize(None)
    combined = pd.concat([prices.loc[:last_observed, BAR_COLUMNS], bars[BAR_COLUMNS]])
    dates = es_sessions(prices.index.min(), pd.Timestamp(end))
    quarters = es_quarters(dates[0].year, dates[-1].year)
    expirations = pd.DatetimeIndex(
        quarters.loc[quarters["expiration"].between(dates[0], dates[-1]), "expiration"]
    )
    extended = prepare_es_daily(combined, dates, expirations)
    output.parent.mkdir(parents=True, exist_ok=True)
    extended.to_csv(output)
    print(f"Appended {len(bars)} bars through {bars.index.max().date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--end", required=True, help="Last completed session, YYYY-MM-DD"
    )
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    extend_prices(options.base, options.output, options.end)
