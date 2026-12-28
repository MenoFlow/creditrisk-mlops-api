FROM python:3.11-slim AS base

LABEL description="Credit Risk Scoring API - FastAPI + XGBoost + SQLAlchemy"

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    DATABASE_URL=sqlite:////app/creditrisk.db PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt .
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 -r requirements-prod.txt

FROM base AS artifacts
RUN pip install --no-cache-dir mlflow-skinny==2.17.2
COPY src/ ./src/
COPY params.yaml ./
COPY data/raw/ ./data/raw/
RUN python src/data_prep.py && python src/train.py && python src/drift_monitor.py

FROM base AS runtime

COPY app/ ./app/
COPY src/ ./src/
COPY alembic/ ./alembic/
COPY params.yaml alembic.ini docker-entrypoint.sh ./
COPY data/raw/ ./data/raw/
COPY --from=artifacts /app/models/ ./models/
COPY --from=artifacts /app/reports/ ./reports/

RUN mkdir -p data/processed models reports && chmod +x docker-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD curl -fs "http://localhost:${PORT:-8000}/health" || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
