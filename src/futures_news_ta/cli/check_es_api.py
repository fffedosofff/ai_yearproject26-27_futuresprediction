"""Compare a running ES service with the final experiment on every test date."""

import argparse
import json
from math import isclose
from pathlib import Path

import pandas as pd
import requests

from futures_news_ta.es_baseline import TA_FEATURES

DATA = Path.cwd() / "data"
REPORT = DATA / "08_reporting/chp3_final"


def check(base_url: str) -> None:
    meta = json.loads((REPORT / "experiment.json").read_text())
    predictions = pd.read_csv(
        REPORT / "fresh_predictions.csv", parse_dates=["signal_date"]
    )
    selected = predictions.loc[predictions["candidate"].eq(meta["serving_candidate"])]
    if (
        not len(selected)
        or len(selected) != meta["fresh_sessions"]
        or not selected.signal_date.is_unique
    ):
        raise ValueError("Incomplete test predictions")
    sessions = pd.read_parquet(
        DATA / "05_model_input/chp3_fresh/es_news_v1.parquet"
    ).set_index("session")
    if not sessions.index.is_unique:
        raise ValueError("Duplicate news sessions")
    with requests.Session() as client:
        health = client.get(f"{base_url}/health", timeout=10)
        health.raise_for_status()
        info = health.json()["model"]
        if (
            info["run_id"] != meta["run_id"]
            or info["candidate"] != meta["serving_candidate"]
        ):
            raise ValueError("The service is running a different experiment")
        for row in selected.itertuples():
            session = sessions.loc[row.signal_date]
            payload = {key: float(session[key]) for key in TA_FEATURES}
            if meta["requires_headlines"]:
                payload["headlines"] = session["headlines"].splitlines()
            response = client.post(f"{base_url}/predict", json=payload, timeout=10)
            response.raise_for_status()
            actual = response.json()
            direction = "up" if row.prediction else "down_or_flat"
            if (
                actual["model"] != info
                or actual["direction"] != direction
                or not isclose(actual["probability_up"], row.score, abs_tol=1e-9)
            ):
                raise ValueError(f"Prediction mismatch on {row.signal_date.date()}")
        invalid = client.post(
            f"{base_url}/predict", json={**payload, "volatility_5": -1}, timeout=10
        )
        if invalid.status_code != 422:
            raise ValueError("Expected HTTP 422 for negative volatility")
    print(
        f"{info['candidate']} ({info['run_id']}): {len(selected)} predictions matched, validation passed"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    check(parser.parse_args().url.rstrip("/"))
