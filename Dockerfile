FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/
WORKDIR /app

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md ./
COPY eval/pyproject.toml ./eval/pyproject.toml
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY kanggraph-rag.worker-glm-5.3-flash.toml ./
RUN uv sync --locked --no-dev \
    && useradd --create-home --uid 10001 worker

ENV PATH="/opt/venv/bin:$PATH" \
    KANGGRAPH_RAG_CONFIG=/app/kanggraph-rag.worker-glm-5.3-flash.toml \
    RAG_BIND_HOST=0.0.0.0 \
    FASTEMBED_CACHE_PATH=/tmp/kanggraph-fastembed-cache \
    PORT=8080

USER 10001:10001
EXPOSE 8080
CMD ["kanggraph-rag-worker"]
