FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    SENTIMENT_MODELE=/models/sentiment.joblib \
    UVICORN_LOG_LEVEL=info

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY api ./api
COPY sentiment_app ./sentiment_app
COPY rag ./rag
COPY llm ./llm

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --log-level \"$UVICORN_LOG_LEVEL\""]
