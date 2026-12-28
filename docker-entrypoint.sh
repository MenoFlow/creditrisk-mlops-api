#!/bin/sh
set -e

# L'image contient déjà le modèle et les rapports : aucun entraînement au réveil.
if [ ! -f "${MODEL_PATH:-models/model.pkl}" ] || [ ! -f "${SCALER_PATH:-models/scaler.pkl}" ]; then
  echo "[entrypoint] Artefacts absents. Reconstruire l'image ou vérifier les volumes models."
  exit 1
fi

# Migrations compatibles SQLite et MySQL avant de servir l'API.
n=0
until alembic upgrade head; do
  n=$((n+1))
  if [ "$n" -ge 10 ]; then echo "[entrypoint] Échec des migrations"; exit 1; fi
  echo "[entrypoint] Base indisponible, nouvelle tentative ($n/10)…"
  sleep 3
done

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --limit-concurrency 8
