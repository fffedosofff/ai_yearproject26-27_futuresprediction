"""Public HTTP request and response schemas."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from futures_news_ta.models.service import ModelInfo

Headline = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrument: Literal["ES"] = "ES"
    ret: FiniteFloat = Field(
        description="Логарифмическая доходность за сессию", examples=[0.003]
    )
    close_over_sma_5: Annotated[
        FiniteFloat,
        Field(gt=-1, description="Цена закрытия / SMA(5) − 1", examples=[0.007]),
    ]
    volatility_5: Annotated[
        FiniteFloat,
        Field(
            ge=0,
            description="Стандартное отклонение пяти доходностей",
            examples=[0.009],
        ),
    ]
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


class Info(BaseModel):
    purpose: str
    model: ModelInfo | None
    research: str


class HistoryEntry(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    candidate: str
    run_id: str
    direction: Literal["up", "down_or_flat"]
    probability_up: float
    elapsed_ms: float


class Stats(BaseModel):
    count: int
    up: int
    down_or_flat: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deleted(BaseModel):
    deleted: int


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parameter: FiniteFloat = Field(
        description="C для логистической регрессии (0.1, 1, 10) или глубина леса (2, 4)"
    )
    threshold: FiniteFloat = Field(default=0.5, ge=0, le=1)


class ExperimentRequest(Parameters):
    candidate: Literal["ta_logistic", "ta_forest"]


class ExperimentInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    run_id: str
    candidate: str
    status: Literal["completed"]
    parameters: Parameters
    dataset_version: str
    created_at: datetime


class Metrics(BaseModel):
    sessions: int
    trades: int
    balanced_accuracy: float
    accuracy: float
    roc_auc: float
    net_bps_per_session: float
    net_pnl_usd: float
    max_drawdown_usd: float
    recall_up: float
    recall_down: float


class Comparison(ExperimentInfo):
    value: float
    metric: str
