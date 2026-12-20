"""Compatibility imports for the original Uvicorn command and API clients."""

from .models.service import ModelInfo
from .server.app import app, create_app
from .server.config import DEFAULT_ARTIFACT
from .server.schemas import (
    Headline,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

__all__ = [
    "app",
    "create_app",
    "DEFAULT_ARTIFACT",
    "Headline",
    "HealthResponse",
    "ModelInfo",
    "PredictionRequest",
    "PredictionResponse",
]
