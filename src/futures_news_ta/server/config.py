"""Runtime settings, resolved at application startup."""

import os
from pathlib import Path

DEFAULT_ARTIFACT = Path("data/06_models/es_model.joblib")
TITLE = "ES Next Session Forecast"
VERSION = "1.0.0"


def artifact_path() -> Path:
    return Path(os.environ.get("ES_MODEL_PATH", DEFAULT_ARTIFACT))
