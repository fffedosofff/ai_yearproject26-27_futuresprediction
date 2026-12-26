from typing import Annotated

from fastapi import APIRouter, Depends, Query

from futures_news_ta.db import history as repository

from .auth import require_admin
from .dependencies import Database
from .schemas import Deleted, HistoryEntry, Stats

router = APIRouter(tags=["История"])


@router.get(
    "/history",
    dependencies=[Depends(require_admin)],
    responses={401: {"description": "Нужен JWT"}, 403: {"description": "Нужен admin"}},
)
def history(
    db: Database,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[HistoryEntry]:
    """Последние прогнозы без исходных текстов и входных признаков."""
    rows = repository.page(db, limit, offset)
    return [HistoryEntry.model_validate(row) for row in rows]


@router.delete(
    "/history",
    dependencies=[Depends(require_admin)],
    responses={401: {"description": "Нужен JWT"}, 403: {"description": "Нужен admin"}},
)
def clear_history(db: Database) -> Deleted:
    """Удалить историю всех прогнозов и сбросить их статистику."""
    return Deleted(deleted=repository.clear(db))


@router.get("/stats")
def stats(db: Database) -> Stats:
    """Успешные прогнозы обоих маршрутов. Время от входа в обработчик до формирования ответа, мс."""
    count, up, mean, p50, p95, p99 = repository.statistics(db)
    return Stats(
        count=count,
        up=up,
        down_or_flat=count - up,
        mean_ms=mean,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
    )
