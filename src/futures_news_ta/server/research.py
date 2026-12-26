from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select

from futures_news_ta.db.tables import Experiment
from futures_news_ta.models.experiments import train
from futures_news_ta.models.training import CANDIDATES

from .auth import require_admin
from .config import prices_path
from .dependencies import Database
from .schemas import Comparison, ExperimentInfo, ExperimentRequest, Metrics

router = APIRouter(tags=["Эксперименты"])


@router.post(
    "/experiments",
    status_code=201,
    dependencies=[Depends(require_admin)],
    responses={
        400: {"description": "Параметр не подходит модели или данные некорректны"},
        401: {"description": "Нужен JWT"},
        403: {"description": "Нужен admin"},
        503: {"description": "Нет данных"},
    },
)
def experiment(payload: ExperimentRequest, db: Database) -> ExperimentInfo:
    """Обучить модель на ES с 05.01.2026 и проверить на периоде 27.10–27.11.2026. Синхронный запуск."""
    if payload.parameter not in CANDIDATES[payload.candidate][2]:
        raise HTTPException(400, "Unsupported parameter for this candidate")
    try:
        row = train(
            prices_path(), payload.candidate, payload.parameter, payload.threshold
        )
    except OSError as exc:
        raise HTTPException(503, "ES prices unavailable") from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, "Invalid or insufficient ES data") from exc
    db.add(row)
    db.commit()
    return ExperimentInfo.model_validate(row)


@router.get("/experiments")
def experiments(
    db: Database,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ExperimentInfo]:
    """Завершённые запуски API, начиная с последнего. Версия данных — SHA-256 исходного CSV."""
    rows = db.scalars(
        select(Experiment).order_by(Experiment.id.desc()).offset(offset).limit(limit)
    )
    return [ExperimentInfo.model_validate(row) for row in rows]


@router.get(
    "/experiments/{id}/metrics",
    responses={404: {"description": "Эксперимент не найден"}},
)
def metrics(id: int, db: Database) -> Metrics:
    """Итоговые показатели на отложенных сессиях, издержки 30 USD на сделку."""
    row = db.get(Experiment, id)
    if row is None:
        raise HTTPException(404, "Unknown experiment")
    return Metrics.model_validate(row.metrics)


@router.get("/models/compare")
def compare(
    db: Database,
    metric: Literal[
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "net_bps_per_session",
        "net_pnl_usd",
        "max_drawdown_usd",
    ] = "balanced_accuracy",
    dataset_version: str | None = None,
) -> list[Comparison]:
    """Сравнить запуски по метрике, лучшие первыми. Для общей выборки укажите dataset_version."""
    query = select(Experiment).order_by(Experiment.id.desc())
    if dataset_version is not None:
        query = query.where(Experiment.dataset_version == dataset_version)
    rows = [
        Comparison(
            **ExperimentInfo.model_validate(row).model_dump(),
            metric=metric,
            value=row.metrics[metric],
        )
        for row in db.scalars(query)
    ]
    return sorted(
        rows, key=lambda item: item.value, reverse=metric != "max_drawdown_usd"
    )
