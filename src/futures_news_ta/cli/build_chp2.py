"""Build the Checkpoint 2 news corpus and session-level ES dataset."""

import argparse
import html
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pandas_market_calendars as mcal
import requests

ROOT = Path.cwd()
PRICE_PATH = ROOT / "data/02_intermediate/es_daily_target.csv"
CACHE = ROOT / "data/01_raw/gdelt_chp2"
OUTPUT = ROOT / "data/05_model_input/chp2"
SOURCE = "https://data.gdeltproject.org/gdeltv2/"
TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>")
TOPIC = re.compile(
    r"\bfederal reserve\b|\bfomc\b|\bfed (?:rate|cuts?|hikes?|chair|policy)\b|"
    r"\bs\s*&\s*p\s*500\b|\bwall street\b|\bus (?:inflation|jobs report|stocks)\b|"
    r"\bconsumer price index\b|\bnonfarm payrolls\b",
    re.IGNORECASE,
)
TITLE_KEY = re.compile(r"\W+")
BATCH_OFFSETS_MIN = (60, 45, 30)
FEATURES = ["ret", "close_over_sma_5", "volatility_5"]


def read_gkg_archive(payload: bytes) -> tuple[int, list[dict]]:
    """Keep English, market-relevant web headlines and their provenance."""
    total_web = 0
    articles = []
    with (
        ZipFile(BytesIO(payload)) as archive,
        archive.open(archive.namelist()[0]) as rows,
    ):
        for raw in rows:
            fields = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
            if len(fields) != 27 or fields[2] != "1" or "-T" in fields[0]:
                continue
            total_web += 1
            if match := TITLE.search(fields[-1]):
                title = " ".join(html.unescape(match.group(1)).split())
                if TOPIC.search(title):
                    articles.append(
                        {"url": fields[4], "domain": fields[3], "title": title}
                    )
    return total_web, articles


def fetch_batch(batch: pd.Timestamp, *, windows_curl: bool = False) -> dict:
    stamp = batch.strftime("%Y%m%d%H%M%S")
    path = CACHE / f"{stamp}.json"
    if path.exists():
        return json.loads(path.read_text())

    url = f"{SOURCE}{stamp}.gkg.csv.zip"
    base = {
        "batch_at": batch.isoformat(),
        "source_url": url,
        "web_articles": None,
        "articles": [],
    }
    for attempt in range(3):
        try:
            if windows_curl:
                response = subprocess.run(
                    ["curl.exe", "-sSL", "--max-time", "65", "-w", "%{http_code}", url],
                    stdout=subprocess.PIPE,
                    check=True,
                )
                payload, status = response.stdout[:-3], response.stdout[-3:]
                if status == b"404":
                    return {**base, "status": "missing"}
                if status != b"200":
                    raise requests.HTTPError(f"GDELT returned {status!r}")
            else:
                result_http = requests.get(url, timeout=(8, 40))
                if result_http.status_code == 404:
                    return {**base, "status": "missing"}
                result_http.raise_for_status()
                payload = result_http.content
            count, articles = read_gkg_archive(payload)
            if count == 0:
                return {**base, "status": "empty_source"}
            result = {
                **base,
                "status": "ok",
                "web_articles": count,
                "articles": articles,
            }
            with tempfile.NamedTemporaryFile(mode="w", dir=CACHE, delete=False) as tmp:
                json.dump(result, tmp, ensure_ascii=False)
            Path(tmp.name).replace(path)
            return result
        except (
            subprocess.CalledProcessError,
            requests.RequestException,
            BadZipFile,
            IndexError,
        ):
            if attempt < 2:
                time.sleep(1 + 2 * attempt)
    return {**base, "status": "failed"}


def download_batches(
    requested: dict, workers: int, *, windows_curl: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    batches: list[dict[str, object]] = []
    articles: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (batch, result) in enumerate(
            zip(
                requested,
                pool.map(partial(fetch_batch, windows_curl=windows_curl), requested),
                strict=True,
            ),
            1,
        ):
            session = requested[batch]
            batches.append(
                {
                    "session": session,
                    **{k: v for k, v in result.items() if k != "articles"},
                }
            )
            if result["status"] == "ok":
                articles.extend(
                    {"session": session, "batch_at": batch, **article}
                    for article in result["articles"]
                )
            if i % 30 == 0:
                successful = sum(row["status"] == "ok" for row in batches)
                print(f"{i}/{len(requested)} пакетов, успешно {successful}", flush=True)
    return pd.DataFrame(batches), pd.DataFrame(
        articles, columns=["session", "batch_at", "url", "domain", "title"]
    )


def build(
    start: str,
    end: str,
    workers: int,
    price_path: Path = PRICE_PATH,
    output: Path = OUTPUT,
    *,
    windows_curl: bool = False,
) -> None:
    prices = pd.read_csv(price_path, parse_dates=["Date", "next_session"]).set_index(
        "Date"
    )
    prices = (
        prices.iloc[prices.index.slice_indexer(start, end)]
        .loc[lambda df: df["y"].notna()]
        .copy()
    )
    schedule = mcal.get_calendar("CME_Equity").schedule(start, end)
    prices["close_utc"] = schedule["market_close"].reindex(prices.index)
    if prices.empty or prices["close_utc"].isna().any():
        raise ValueError(
            "Требуются таргет ES и время закрытия для всех выбранных сессий"
        )
    requested = {
        close.floor("15min") - pd.Timedelta(minutes=offset): session
        for session, close in prices["close_utc"].items()
        for offset in BATCH_OFFSETS_MIN
    }

    CACHE.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    batches, articles = download_batches(requested, workers, windows_curl=windows_curl)
    if articles.empty:
        raise RuntimeError("GDELT не вернул ни одного подходящего заголовка")
    batches["batch_at"] = pd.to_datetime(batches["batch_at"], utc=True)
    batches["available_at"] = batches["batch_at"] + pd.Timedelta(minutes=15)
    batches["close_utc"] = batches["session"].map(prices["close_utc"])
    articles["available_at"] = articles["batch_at"] + pd.Timedelta(minutes=15)
    cutoff = articles["session"].map(prices["close_utc"])
    if not articles["available_at"].lt(cutoff).all():
        raise AssertionError("Заголовок сопоставлен с сессией до его доступности")

    articles["title_key"] = (
        articles["title"]
        .str.casefold()
        .str.replace(TITLE_KEY, " ", regex=True)
        .str.strip()
    )
    articles = articles.sort_values(["batch_at", "url"], kind="stable")
    unique = (
        articles.drop_duplicates(["session", "url"])
        .drop_duplicates(["session", "title_key"])
        .drop(columns="title_key")
    )
    per_session = prices.rename_axis("session").reset_index()
    per_session["expected_batches"] = len(BATCH_OFFSETS_MIN)
    per_session["observed_batches"] = (
        per_session["session"]
        .map(batches["status"].eq("ok").groupby(batches["session"]).sum())
        .fillna(0)
        .astype(int)
    )
    per_session["news_complete"] = per_session["observed_batches"].eq(
        len(BATCH_OFFSETS_MIN)
    )
    per_session["raw_headlines"] = (
        per_session["session"]
        .map(articles.groupby("session").size())
        .fillna(0)
        .astype(int)
    )
    per_session["unique_headlines"] = (
        per_session["session"]
        .map(unique.groupby("session").size())
        .fillna(0)
        .astype(int)
    )
    per_session["news_count"] = (
        per_session["unique_headlines"]
        .astype("Int64")
        .where(per_session["news_complete"])
    )
    per_session["headlines"] = (
        per_session["session"]
        .map(unique.groupby("session")["title"].agg("\n".join))
        .fillna("")
        .where(per_session["news_complete"])
    )
    per_session["ready_for_comparison"] = per_session["news_complete"] & per_session[
        FEATURES
    ].notna().all(axis=1)

    batches.to_csv(output / "gdelt_coverage.csv", index=False)
    unique.to_parquet(output / "gdelt_headlines.parquet", index=False)
    per_session.to_parquet(output / "es_news_v1.parquet", index=False)
    manifest = {
        "version": "chp2-v1",
        "source": SOURCE,
        "start_requested": start,
        "end_requested": end,
        "batch_offsets_before_close_minutes": BATCH_OFFSETS_MIN,
        "assumed_batch_delay_minutes": 15,
        "sessions": len(per_session),
        "complete_news_sessions": int(per_session["news_complete"].sum()),
        "ready_for_comparison": int(per_session["ready_for_comparison"].sum()),
        "raw_headlines": len(articles),
        "unique_headlines": len(unique),
        "batch_status_counts": batches["status"].value_counts().to_dict(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prices", type=Path, default=PRICE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    build(options.start, options.end, options.workers, options.prices, options.output)
