"""Fetch the two ES snapshots and the GDELT corpus via Windows curl from WSL."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from futures_news_ta.es import es_quarters, es_sessions, prepare_es_daily

from .build_chp2 import build
from .extend_es_prices import BAR_COLUMNS, BASE, OUTPUT, ROOT

START = pd.Timestamp("2015-01-01")
BASE_END = pd.Timestamp("2026-10-26")
FINAL_END = pd.Timestamp("2026-11-27")


def yahoo_bars() -> pd.DataFrame:
    start = int(START.tz_localize("America/New_York").timestamp())
    stop = int(
        (FINAL_END + pd.Timedelta(days=1)).tz_localize("America/New_York").timestamp()
    )
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/ES%3DF"
        f"?period1={start}&period2={stop}&interval=1d"
    )
    response = subprocess.run(
        [
            "curl.exe",
            "-fsSL",
            "--max-time",
            "90",
            "--retry",
            "2",
            "-A",
            "Mozilla/5.0",
            url,
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    chart = json.loads(response.stdout)["chart"]["result"][0]
    bars = pd.DataFrame(chart["indicators"]["quote"][0]).rename(columns=str.title)
    bars["Adj Close"] = chart["indicators"]["adjclose"][0]["adjclose"]
    timestamps = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
    bars.index = (
        timestamps.tz_convert(chart["meta"]["exchangeTimezoneName"])
        .tz_localize(None)
        .normalize()
    )
    bars = bars.loc[START:FINAL_END, BAR_COLUMNS]
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Invalid Yahoo session index")
    return bars


def write_prices(bars: pd.DataFrame, end: pd.Timestamp, path: Path) -> None:
    sessions = es_sessions(START, end)
    expirations = pd.DatetimeIndex(es_quarters(START.year, end.year)["expiration"])
    data = prepare_es_daily(bars, sessions, expirations)
    if pd.isna(data.at[end, "Close"]) or data["Close"].count() < 2900:
        raise ValueError(f"Incomplete Yahoo history through {end.date()}")
    data.to_csv(path)


def main() -> None:
    bars = yahoo_bars()
    BASE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BASE.parent) as tmp:
        for path, end in [(BASE, BASE_END), (OUTPUT, FINAL_END)]:
            write_prices(bars, end, Path(tmp) / path.name)
        for path in (BASE, OUTPUT):
            (Path(tmp) / path.name).replace(path)
    build("2026-01-05", "2026-10-23", 8, windows_curl=True)
    build(
        "2026-10-27",
        "2026-11-27",
        8,
        OUTPUT,
        ROOT / "data/05_model_input/chp3_fresh",
        windows_curl=True,
    )


if __name__ == "__main__":
    main()
