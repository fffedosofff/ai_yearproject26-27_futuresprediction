"""Load the existing two-part joblib bundle and adapt sklearn pipelines."""

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .service import ForecastService, ModelInfo


@dataclass(frozen=True)
class SklearnPredictor:
    pipeline: Pipeline

    def probability_up(self, features: Mapping[str, float | str]) -> float:
        probabilities = self.pipeline.predict_proba(pd.DataFrame([features]))
        return float(probabilities[0, 1])


def load_service(path: Path) -> ForecastService | None:
    if not path.is_file():
        return None
    return read_bundle(path)


def read_bundle(path: Path | BytesIO) -> ForecastService:
    bundle = joblib.load(path)
    return ForecastService(
        predictor=SklearnPredictor(bundle["model"]),
        info=ModelInfo.model_validate(bundle["metadata"]),
    )


def save_artifact(path: Path, model: Pipeline, metadata: dict) -> None:
    """Publish a complete bundle atomically so concurrent readers see one version."""
    info = {**metadata, "candidate": metadata["serving_candidate"]}
    ModelInfo.model_validate(info)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        joblib.dump({"metadata": info, "model": model}, temporary)
        temporary.replace(path)
