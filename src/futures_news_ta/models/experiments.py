"""Run a bounded ES holdout experiment on the configured market snapshot."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from futures_news_ta.db.tables import Experiment
from futures_news_ta.es_baseline import apply_costs, evaluation_sample, temporal_split

from .evaluation import FRESH_END, FRESH_START, metrics_for, predictions_for
from .training import final_pipeline


def train(path: Path, candidate: str, parameter: float, threshold: float) -> Experiment:
    raw = path.read_bytes()
    prices = pd.read_csv(BytesIO(raw), parse_dates=["Date", "next_session"]).set_index(
        "Date"
    )
    sample = evaluation_sample(prices)
    sample = sample.loc[sample.index >= pd.Timestamp("2026-01-05")]
    development, test = temporal_split(sample, FRESH_START, FRESH_END)
    model = final_pipeline(candidate, parameter).fit(development, development["y"])
    scores = model.predict_proba(test)[:, 1]
    predictions = predictions_for(test, scores, threshold)
    metrics = metrics_for(apply_costs(predictions, 30.0))
    run_id = uuid4().hex
    metadata = {
        "candidate": candidate,
        "threshold": threshold,
        "run_id": run_id,
        "last_training_label": str(development["next_session"].max().date()),
        "requires_headlines": False,
    }
    output = BytesIO()
    joblib.dump({"model": model, "metadata": metadata}, output)
    return Experiment(
        run_id=run_id,
        candidate=candidate,
        dataset_version=sha256(raw).hexdigest(),
        parameters={"parameter": parameter, "threshold": threshold},
        status="completed",
        metrics={key: float(value) for key, value in metrics.items()},
        artifact=output.getvalue(),
    )
