from datetime import date

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from futures_news_ta.es_final import Word2VecDocuments, final_pipeline
from futures_news_ta.models.service import ForecastService, ModelInfo
from futures_news_ta.server.app import create_app

FEATURES = {"ret": 0.01, "close_over_sma_5": 0.02, "volatility_5": 0.01}


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")


def write_artifact(path, candidate: str, needs_text: bool):
    train = pd.DataFrame(
        {
            "ret": [-0.02, -0.01, 0.01, 0.02],
            "close_over_sma_5": [0.0] * 4,
            "volatility_5": [0.01] * 4,
            "headlines": ["fed holds", "fed holds", "fed cuts", "fed cuts"],
        }
    )
    model = final_pipeline(candidate, 1).fit(train, [0, 0, 1, 1])
    metadata = {
        "candidate": candidate,
        "run_id": "test-run",
        "threshold": 0.5,
        "last_training_label": "2026-10-26",
        "requires_headlines": needs_text,
    }
    joblib.dump({"metadata": metadata, "model": model}, path)
    return model


def test_api_matches_the_trained_artifact(tmp_path) -> None:
    path = tmp_path / "es.joblib"
    model = write_artifact(path, "ta_logistic", False)
    with TestClient(create_app(path)) as client:
        health = client.get("/health")
        result = client.post("/predict", json=FEATURES)
        invalid = client.post("/predict", json={**FEATURES, "volatility_5": -1})

    assert health.status_code == 200
    assert health.json()["model"]["run_id"] == "test-run"
    assert result.status_code == 200
    score = model.predict_proba(pd.DataFrame([FEATURES]))[0, 1]
    assert result.json()["probability_up"] == pytest.approx(score)
    assert result.json()["direction"] == ("up" if score >= 0.5 else "down_or_flat")
    assert invalid.status_code == 422


def test_api_distinguishes_missing_headlines_from_an_empty_news_window(
    tmp_path,
) -> None:
    path = tmp_path / "es.joblib"
    write_artifact(path, "ta_tfidf", True)
    with TestClient(create_app(path)) as client:
        assert client.post("/predict", json=FEATURES).status_code == 422
        assert (
            client.post("/predict", json={**FEATURES, "headlines": []}).status_code
            == 200
        )


def test_api_marks_missing_artifact_unavailable(tmp_path) -> None:
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=FEATURES).status_code == 503


def test_word2vec_uses_training_vocabulary_and_handles_unseen_terms() -> None:
    train = pd.Series(["fed holds rates", "fed holds rates"])
    features = Word2VecDocuments().fit(train)

    assert features.transform(pd.Series(["unseen term"]))[0].tolist() == [0.0] * 16
    assert features.transform(pd.Series(["fed holds"])).any()


def test_injected_predictor_uses_model_threshold_and_loads_once(tmp_path, monkeypatch):
    path = tmp_path / "custom.model"
    loaded = []

    class CustomPredictor:
        def probability_up(self, features):
            assert features == {**FEATURES, "headlines": "fed holds\nfed cuts"}
            return 0.6

    def load(model_path):
        loaded.append(model_path)
        return ForecastService(
            CustomPredictor(),
            ModelInfo(
                candidate="custom",
                run_id="custom-run",
                last_training_label=date(2026, 10, 26),
                threshold=0.7,
                requires_headlines=True,
            ),
        )

    app = create_app(loader=load)
    monkeypatch.setenv("ES_MODEL_PATH", str(path))
    with TestClient(app) as client:
        assert client.get("/health").json()["model"]["candidate"] == "custom"
        for _ in range(2):
            result = client.post(
                "/predict", json={**FEATURES, "headlines": [" fed holds ", "fed cuts"]}
            )
            assert result.json()["direction"] == "down_or_flat"
            assert result.json()["probability_up"] == 0.6
    assert loaded == [path]
