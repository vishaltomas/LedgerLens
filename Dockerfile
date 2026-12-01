FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml config.py ./
COPY ingest/ ingest/
COPY rag/ rag/
COPY app/ app/
RUN pip install .

ARG EMBEDDING_MODEL_NAME=BAAI/bge-base-en-v1.5
# Downloads the model intialy
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL_NAME}', device='cpu')"
ENV HF_HUB_OFFLINE=1

RUN useradd --create-home --uid 1000 ledgerlens && chown -R ledgerlens /app
USER ledgerlens

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]