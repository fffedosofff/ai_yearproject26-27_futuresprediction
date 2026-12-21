"""Compose the HTTP application and load one model per worker."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from futures_news_ta.models.artifacts import load_service
from futures_news_ta.models.service import ForecastService

from . import config
from .routes import router


def create_app(
    model_path: Path | None = None,
    *,
    loader: Callable[[Path], ForecastService | None] = load_service,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = loader(model_path or config.artifact_path())
        try:
            yield
        finally:
            app.state.service = None

    app = FastAPI(title=config.TITLE, version=config.VERSION, lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
