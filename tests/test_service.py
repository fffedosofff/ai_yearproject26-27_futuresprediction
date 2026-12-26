import secrets
import time

import jwt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from futures_news_ta.server.app import create_app

FEATURES = {"ret": 0.001, "close_over_sma_5": 0.002, "volatility_5": 0.01}
PARAMS = {"candidate": "ta_logistic", "parameter": 1}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    key = secrets.token_hex(32)
    password = secrets.token_hex(16)
    monkeypatch.setenv("JWT_SECRET", key)
    monkeypatch.setenv("ADMIN_PASSWORD", password)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/service.db")
    monkeypatch.setenv("ES_MODEL_PATH", str(tmp_path / "absent.joblib"))
    prices = tmp_path / "prices.csv"
    monkeypatch.setenv("ES_PRICES_PATH", str(prices))
    dates = pd.bdate_range("2026-10-01", "2026-11-18")
    labels = [i % 2 for i in range(len(dates))]
    pd.DataFrame(
        {
            "Date": dates,
            "next_session": dates + pd.offsets.BDay(),
            "Open": 100,
            "Close": 101,
            "y": labels,
            "ret": labels,
            "close_over_sma_5": 0.01,
            "volatility_5": 0.01,
        }
    ).to_csv(prices, index=False)
    return key, password


def test_access_and_contract(settings):
    key, password = settings
    with TestClient(create_app()) as client:
        assert client.get("/info").json()["purpose"]
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").json()["paths"]["/experiments"]["post"][
            "security"
        ]
        assert client.post("/forward", json={}).status_code == 422
        assert client.post("/forward", json=FEATURES).status_code == 503
        assert (
            client.post(
                "/token", json={"username": "admin", "password": password + "!"}
            ).status_code
            == 401
        )
        assert client.post("/experiments", json=PARAMS).status_code == 401
        assert client.get("/history").status_code == 401
        assert client.delete("/history").status_code == 401
        assert client.get("/experiments/99/metrics").status_code == 404
        assert (
            client.post("/forward?experiment_id=99", json=FEATURES).status_code == 404
        )
        for subject, ttl, status in [("admin", -5, 401), ("reader", 60, 403)]:
            now = int(time.time())
            token = jwt.encode(
                {"sub": subject, "iat": now - 30, "exp": now + ttl},
                key,
                algorithm="HS256",
            )
            assert (
                client.delete(
                    "/history", headers={"Authorization": "Bearer " + token}
                ).status_code
                == status
            )


def test_experiment_prediction_and_persistence(settings):
    _, password = settings
    with TestClient(create_app()) as client:
        token = client.post(
            "/token", json={"username": "admin", "password": password}
        ).json()["access_token"]
        auth = {"Authorization": "Bearer " + token}
        assert (
            client.post(
                "/experiments", json={**PARAMS, "parameter": -1}, headers=auth
            ).status_code
            == 400
        )
        for params in [PARAMS, {"candidate": "ta_forest", "parameter": 2}]:
            response = client.post("/experiments", json=params, headers=auth)
            assert response.status_code == 201
            result = response.json()
            assert (
                client.get(f"/experiments/{result['id']}/metrics").json()["sessions"]
                > 0
            )
        assert len(client.get("/experiments").json()) == 2
        scores = client.get("/models/compare?metric=accuracy").json()
        assert len(scores) == 2 and scores[0]["value"] >= scores[1]["value"]
    with TestClient(create_app()) as client:
        response = client.post("/forward?experiment_id=2", json=FEATURES)
        assert response.json()["model"]["candidate"] == "ta_forest"
        assert (
            client.get("/history", headers=auth).json()[0]["run_id"] == result["run_id"]
        )
        stats = client.get("/stats").json()
        assert stats["count"] == 1 and stats["p99_ms"] >= stats["p50_ms"] >= 0
        assert client.delete("/history", headers=auth).json() == {"deleted": 1}
        assert client.get("/stats").json()["p95_ms"] is None
        assert len(client.get("/experiments").json()) == 2
