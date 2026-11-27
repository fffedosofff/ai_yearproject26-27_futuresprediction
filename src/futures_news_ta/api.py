"""FastAPI endpoints for the versioned ES prediction artifact."""

import os
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from futures_news_ta.es_baseline import TA_FEATURES

DEFAULT_ARTIFACT = Path("data/06_models/es_model.joblib")
Headline = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrument: Literal["ES"] = "ES"
    ret: FiniteFloat
    close_over_sma_5: Annotated[FiniteFloat, Field(gt=-1)]
    volatility_5: Annotated[FiniteFloat, Field(ge=0)]
    headlines: list[Headline] | None = None


class ModelInfo(BaseModel):
    candidate: str
    run_id: str
    last_training_label: date
    threshold: Annotated[FiniteFloat, Field(ge=0, le=1)]
    requires_headlines: bool


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    model: ModelInfo | None = None


class PredictionResponse(BaseModel):
    instrument: Literal["ES"] = "ES"
    horizon_sessions: Literal[1] = 1
    direction: Literal["up", "down_or_flat"]
    probability_up: FiniteFloat
    model: ModelInfo


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_path or Path(os.environ.get("ES_MODEL_PATH", DEFAULT_ARTIFACT))
        app.state.bundle = None
        if path.is_file():
            bundle = joblib.load(path)
            info = ModelInfo.model_validate(bundle["metadata"])
            app.state.bundle = (bundle["model"], info)
        yield

    app = FastAPI(title="ES Next Session Forecast", version="1.0.0", lifespan=lifespan)

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    def health(response: Response) -> HealthResponse:
        bundle = app.state.bundle
        if bundle is None:
            response.status_code = 503
            return HealthResponse(status="unavailable")
        return HealthResponse(status="ready", model=bundle[1])

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="ES model artifact unavailable")
        model, info = bundle
        features = {name: getattr(payload, name) for name in TA_FEATURES}
        if info.requires_headlines:
            if payload.headlines is None:
                raise HTTPException(
                    status_code=422, detail="headlines is required by this model"
                )
            features["headlines"] = "\n".join(payload.headlines)
        probability = float(model.predict_proba(pd.DataFrame([features]))[0, 1])
        return PredictionResponse(
            direction="up" if probability >= info.threshold else "down_or_flat",
            probability_up=probability,
            model=info,
        )

    return app


app = create_app()
