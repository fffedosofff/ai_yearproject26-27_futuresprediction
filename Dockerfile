FROM ghcr.io/astral-sh/uv:0.12.17 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV PATH="/app/.venv/bin:$PATH" \
    UV_LINK_MODE=copy \
    ES_MODEL_PATH=/opt/es/es_model.joblib
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,id=es-uv-cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,id=es-uv-cache,target=/root/.cache/uv uv sync --locked --no-dev
COPY data/06_models/es_model.joblib /opt/es/es_model.joblib

USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["uvicorn", "futures_news_ta.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
