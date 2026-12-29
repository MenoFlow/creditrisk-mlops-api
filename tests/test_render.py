"""Contrôles du démarrage Render : vraie migration SQLite et imports différés."""
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

ROOT = Path(__file__).resolve().parents[1]


def test_import_does_not_load_monitoring_or_training():
    subprocess.run([
        sys.executable, "-c",
        "import sys; import app.main; "
        "assert not any(n == 'evidently' or n.startswith('evidently.') for n in sys.modules); "
        "assert 'mlflow' not in sys.modules; assert 'shap' not in sys.modules",
    ], cwd=ROOT, check=True)


def test_sqlite_migration_creates_tables_and_datasets(tmp_path):
    url = f"sqlite:///{tmp_path / 'creditrisk.db'}"
    env = {**os.environ, "DATABASE_URL": url}
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"],
                   cwd=ROOT, env=env, check=True)
    # Le deuxième démarrage ne doit pas dupliquer les tables ni les datasets.
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"],
                   cwd=ROOT, env=env, check=True)
    engine = create_engine(url)
    assert {"predictions", "model_versions", "drift_runs"} <= set(inspect(engine).get_table_names())
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM dataset_versions")).scalar() == 2
    engine.dispose()


def test_lifespan_shares_real_artifacts():
    from app.main import app
    from app.services.model_store import store
    import app.main as main

    assert (ROOT / "models/model.pkl").is_file(), "Entraîner le modèle avant ce test."
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        assert main.predictor.model is store.model
        assert main.predictor.scaler is store.scaler
        assert store.model.get_params()["n_jobs"] == 1


def test_entrypoint_uses_port_and_migrates_without_training(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "alembic": "printf 'migration:%s\\n' \"$*\"",
        "uvicorn": "printf 'serve:%s\\n' \"$*\"",
    }.items():
        command = bin_dir / name
        command.write_text("#!/bin/sh\n" + body + "\n")
        command.chmod(0o755)
    for name in ("model.pkl", "scaler.pkl"):
        (tmp_path / name).touch()
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "MODEL_PATH": str(tmp_path / "model.pkl"),
           "SCALER_PATH": str(tmp_path / "scaler.pkl"), "PORT": "7860"}
    result = subprocess.run(["sh", str(ROOT / "docker-entrypoint.sh")],
                            cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
    assert "migration:upgrade head" in result.stdout
    assert "--host 0.0.0.0 --port 7860 --workers 1" in result.stdout
    assert "--limit-concurrency 8" in result.stdout
    env.pop("PORT")
    result = subprocess.run(["sh", str(ROOT / "docker-entrypoint.sh")],
                            cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
    assert "--port 8000" in result.stdout


def test_entrypoint_refuses_missing_artifacts(tmp_path):
    result = subprocess.run(["sh", str(ROOT / "docker-entrypoint.sh")], cwd=tmp_path,
                            env={**os.environ, "MODEL_PATH": str(tmp_path / "absent.pkl")},
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert "Artefacts absents" in result.stdout
