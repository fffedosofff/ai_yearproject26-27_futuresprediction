"""Prediction rules shared by HTTP and offline consumers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, FiniteFloat


class ModelInfo(BaseModel):
    candidate: str
    run_id: str
    last_training_label: date
    threshold: Annotated[FiniteFloat, Field(ge=0, le=1)]
    requires_headlines: bool


class Predictor(Protocol):
    def probability_up(self, features: Mapping[str, float | str]) -> float: ...


class MissingHeadlines(ValueError):
    """The selected model needs an explicit news window."""


@dataclass(frozen=True)
class Forecast:
    direction: Literal["up", "down_or_flat"]
    probability_up: float


@dataclass(frozen=True)
class ForecastService:
    predictor: Predictor
    info: ModelInfo

    def predict(
        self, features: Mapping[str, float], headlines: Sequence[str] | None = None
    ) -> Forecast:
        inputs: dict[str, float | str] = dict(features)
        if self.info.requires_headlines:
            if headlines is None:
                raise MissingHeadlines("headlines is required by this model")
            inputs["headlines"] = "\n".join(headlines)
        probability = self.predictor.probability_up(inputs)
        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability returned by predictor")
        return Forecast(
            direction="up" if probability >= self.info.threshold else "down_or_flat",
            probability_up=probability,
        )
