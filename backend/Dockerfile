FROM python:3.12-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.cache/huggingface

# CPU-only torch keeps the image ~2GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml .
COPY src/ src/
RUN pip install ".[ml]"

RUN useradd -m appuser && mkdir -p /app/data /app/.cache && chown -R appuser /app
USER appuser

# bake the models into the image so the container starts without downloading
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import httpx, sys; sys.exit(httpx.get('http://localhost:8000/health').status_code != 200)"
CMD ["uvicorn", "rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
