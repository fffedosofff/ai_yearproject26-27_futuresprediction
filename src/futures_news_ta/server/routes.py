"""Map FastAPI requests and domain errors to the public API."""

from io import BytesIO
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from futures_news_ta.db.tables import Experiment, Prediction
from futures_news_ta.es_baseline import TA_FEATURES
from futures_news_ta.models.artifacts import read_bundle
from futures_news_ta.models.service import ForecastService, MissingHeadlines

from .dependencies import Database
from .schemas import HealthResponse, Info, PredictionRequest, PredictionResponse

router = APIRouter()


def get_service(request: Request) -> ForecastService | None:
    return request.app.state.service


Service = Annotated[ForecastService | None, Depends(get_service)]


@router.get("/info")
def info(service: Service) -> Info:
    return Info(
        purpose="Прогноз роста E-mini S&P 500 к следующему закрытию",
        model=service.info if service else None,
        research="Сравнение технических признаков и новостных заголовков. API обучает логистическую регрессию и случайный лес на котировках ES.",
    )


@router.get("/health", responses={503: {"model": HealthResponse}})
def health(response: Response, service: Service, db: Database) -> HealthResponse:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        response.status_code = 503
        return HealthResponse(status="unavailable")
    if service is None:
        response.status_code = 503
        return HealthResponse(status="unavailable")
    return HealthResponse(status="ready", model=service.info)


@router.post(
    "/forward",
    responses={
        404: {"description": "Неизвестный эксперимент"},
        503: {"description": "Модель недоступна"},
    },
)
@router.post(
    "/predict",
    responses={
        404: {"description": "Неизвестный эксперимент"},
        503: {"description": "Модель недоступна"},
    },
)
def predict(
    payload: PredictionRequest,
    service: Service,
    db: Database,
    experiment_id: Annotated[int | None, Query(gt=0)] = None,
) -> PredictionResponse:
    """Передайте признаки в долях единицы. Без experiment_id используется основная модель."""
    start = perf_counter()
    if experiment_id is not None:
        row = db.get(Experiment, experiment_id)
        if row is None:
            raise HTTPException(404, "Unknown experiment")
        service = read_bundle(BytesIO(row.artifact))
    if service is None:
        raise HTTPException(status_code=503, detail="ES model artifact unavailable")
    features = {name: getattr(payload, name) for name in TA_FEATURES}
    try:
        forecast = service.predict(features, payload.headlines)
    except MissingHeadlines as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result = PredictionResponse(
        direction=forecast.direction,
        probability_up=forecast.probability_up,
        model=service.info,
    )
    db.add(
        Prediction(
            candidate=service.info.candidate,
            run_id=service.info.run_id,
            direction=result.direction,
            probability_up=result.probability_up,
            elapsed_ms=(perf_counter() - start) * 1000,
        )
    )
    db.commit()
    return result
