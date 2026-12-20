"""Public HTTP request and response schemas."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from futures_news_ta.models.service import ModelInfo

Headline = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrument: Literal["ES"] = "ES"
    ret: FiniteFloat
    close_over_sma_5: Annotated[FiniteFloat, Field(gt=-1)]
    volatility_5: Annotated[FiniteFloat, Field(ge=0)]
    headlines: list[Headline] | None = None


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    model: ModelInfo | None = None


class PredictionResponse(BaseModel):
    instrument: Literal["ES"] = "ES"
    horizon_sessions: Literal[1] = 1
    direction: Literal["up", "down_or_flat"]
    probability_up: FiniteFloat
    model: ModelInfo
