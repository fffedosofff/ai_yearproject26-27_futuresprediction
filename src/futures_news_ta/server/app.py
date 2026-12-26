"""Compose the HTTP application and load one model per worker."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from futures_news_ta.db.database import connect, database_url, migrate
from futures_news_ta.models.artifacts import load_service
from futures_news_ta.models.service import ForecastService

from . import auth, config, history, research
from .routes import router


def create_app(
    model_path: Path | None = None,
    *,
    db_url: str | None = None,
    loader: Callable[[Path], ForecastService | None] = load_service,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = loader(model_path or config.artifact_path())
        engine = connect(db_url or database_url())
        app.state.engine = engine
        try:
            migrate(engine)
            yield
        finally:
            engine.dispose()
            app.state.service = None

    app = FastAPI(
        title=config.TITLE,
        version=config.VERSION,
        lifespan=lifespan,
        description="Прогноз ES на одну сессию. Для закрытых операций вызовите POST /token с username=admin и паролем ADMIN_PASSWORD. Скопируйте access_token в Authorize без префикса Bearer. Срок действия — 30 минут.",
    )
    app.include_router(auth.router)
    app.include_router(router)
    app.include_router(research.router)
    app.include_router(history.router)
    return app


app = create_app()
