# LogSage API / workers image (CPU-only, slim).
#   docker build -t logsage-app .
#   docker build --build-arg PRELOAD_MODELS=true -t logsage-app .   # bake models in (faster cold start on free hosts)
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/models

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

WORKDIR /app
# Dependencies first (cached layer); torch comes from the CPU-only index configured in pyproject.toml.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY agent ./agent
COPY ingest ./ingest
COPY evals ./evals
COPY finetune/__init__.py finetune/labels.py ./finetune/
COPY scripts ./scripts

ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then python -c "from app.models import get_embed_model, get_reranker; get_embed_model(); get_reranker()"; fi

RUN useradd --create-home --uid 1000 logsage && mkdir -p /models /app/data && chown -R logsage /models /app/data
USER logsage

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fs http://localhost:${PORT:-8000}/health || exit 1
# $PORT is set by Render / Hugging Face Spaces (7860); defaults to 8000 locally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
