FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_DB=/app/data/rag.db \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY policies ./policies
COPY data/eval ./data/eval
COPY data/corpus/sources.yaml data/corpus/NOTICE.md ./data/corpus/

RUN pip install --no-cache-dir --upgrade pip uv_build && \
    pip install --no-cache-dir .

EXPOSE 8000

CMD ["rag-gate", "serve", "--host", "0.0.0.0", "--port", "8000", "--preload"]
