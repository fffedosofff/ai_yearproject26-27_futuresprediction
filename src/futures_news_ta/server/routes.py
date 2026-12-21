"""Map FastAPI requests and domain errors to the public API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from futures_news_ta.es_baseline import TA_FEATURES
from futures_news_ta.models.service import ForecastService, MissingHeadlines

from .schemas import HealthResponse, PredictionRequest, PredictionResponse

router = APIRouter()


def get_service(request: Request) -> ForecastService | None:
    return request.app.state.service


Service = Annotated[ForecastService | None, Depends(get_service)]


@router.get("/health", responses={503: {"model": HealthResponse}})
def health(response: Response, service: Service) -> HealthResponse:
    if service is None:
        response.status_code = 503
        return HealthResponse(status="unavailable")
    return HealthResponse(status="ready", model=service.info)


@router.post("/predict")
def predict(payload: PredictionRequest, service: Service) -> PredictionResponse:
    if service is None:
        raise HTTPException(status_code=503, detail="ES model artifact unavailable")
    features = {name: getattr(payload, name) for name in TA_FEATURES}
    try:
        forecast = service.predict(features, payload.headlines)
    except MissingHeadlines as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(
        direction=forecast.direction,
        probability_up=forecast.probability_up,
        model=service.info,
    )
