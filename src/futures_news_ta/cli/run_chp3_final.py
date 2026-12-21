"""Tune checkpoint models, evaluate a fresh window, and export the serving artifact."""

import hashlib
import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from futures_news_ta.es_baseline import evaluation_sample
from futures_news_ta.es_news import news_evaluation_sample
from futures_news_ta.models.artifacts import save_artifact
from futures_news_ta.models.evaluation import evaluate

ROOT = Path.cwd()
BASE_PRICES = ROOT / "data/02_intermediate/es_daily_target.csv"
FRESH_PRICES = ROOT / "data/02_intermediate/es_daily_extended.csv"
BASE_NEWS = ROOT / "data/05_model_input/chp2/es_news_v1.parquet"
FRESH_NEWS = ROOT / "data/05_model_input/chp3_fresh/es_news_v1.parquet"
REPORT = ROOT / "data/08_reporting/chp3_final"
TRACKING = ROOT / "data/08_reporting/chp3_baseline/tracking.sqlite"
ARTIFACT = ROOT / "data/06_models/es_model.joblib"


def load_sample(prices_path: Path, news_path: Path) -> pd.DataFrame:
    prices = pd.read_csv(prices_path, parse_dates=["Date", "next_session"]).set_index(
        "Date"
    )
    return news_evaluation_sample(evaluation_sample(prices), pd.read_parquet(news_path))


def main() -> None:
    result = evaluate(
        load_sample(BASE_PRICES, BASE_NEWS), load_sample(FRESH_PRICES, FRESH_NEWS)
    )
    tables = result.tables
    fresh_metrics = tables["fresh_metrics.csv"].set_index("candidate")
    REPORT.mkdir(parents=True, exist_ok=True)
    TRACKING.parent.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(REPORT / filename, index=False)
    metadata = {
        **result.metadata,
        "input_hashes": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (BASE_PRICES, BASE_NEWS, FRESH_PRICES, FRESH_NEWS)
        },
    }
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    uri = f"sqlite:///{TRACKING}"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("chp3-es-final")
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(
            "chp3-es-final", artifact_location=(REPORT / "mlflow_artifacts").as_uri()
        )
    )
    with mlflow.start_run(
        experiment_id=experiment_id, run_name="chp3-word2vec-forest"
    ) as run:
        metadata["run_id"] = run.info.run_id
        (REPORT / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        save_artifact(ARTIFACT, result.model, metadata)
        mlflow.log_params({key: str(value) for key, value in metadata.items()})
        for candidate, metrics in fresh_metrics.iterrows():
            mlflow.log_metrics(
                {
                    f"fresh.{candidate}.{name}": float(value)
                    for name, value in metrics.items()
                    if pd.notna(value)
                }
            )
        for filename in (*tables, "experiment.json"):
            mlflow.log_artifact(str(REPORT / filename))
        mlflow.log_artifact(str(ARTIFACT))
    print(fresh_metrics.round(4).to_string(), flush=True)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
