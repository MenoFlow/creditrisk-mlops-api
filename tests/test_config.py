"""Tests unitaires de la configuration centralisée."""
import os

import pytest

from app.core.config import Settings, get_settings


def test_default_values():
    s = Settings(_env_file=None)
    assert s.app_version == "1.1.0"
    assert s.database_url == "sqlite:///./creditrisk.db"
    assert s.cors_origins == "http://localhost:3000"
    assert s.model_path == "models/model.pkl"
    assert s.scaler_path == "models/scaler.pkl"
    assert s.metrics_path == "reports/metrics.json"
    assert s.params_path == "params.yaml"


@pytest.mark.parametrize(
    "cors_origins, expected",
    [
        ("http://localhost:3000", ["http://localhost:3000"]),
        ("http://a.com, http://b.com", ["http://a.com", "http://b.com"]),
        ("http://a.com, , http://b.com,", ["http://a.com", "http://b.com"]),
        ("", []),
        ("   , ,  ", []),
    ],
)
def test_cors_origin_list(cors_origins, expected):
    s = Settings(_env_file=None, cors_origins=cors_origins)
    assert s.cors_origin_list == expected


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@host/db")
    monkeypatch.setenv("CORS_ORIGINS", "http://x.com,http://y.com")
    monkeypatch.setenv("APP_VERSION", "2.0.0")
    monkeypatch.setenv("MODEL_PATH", "m/model.pkl")
    monkeypatch.setenv("SCALER_PATH", "m/scaler.pkl")
    monkeypatch.setenv("METRICS_PATH", "r/metrics.json")
    monkeypatch.setenv("PARAMS_PATH", "p.yaml")
    s = Settings(_env_file=None)
    assert s.database_url == "postgresql://user:pass@host/db"
    assert s.cors_origins == "http://x.com,http://y.com"
    assert s.app_version == "2.0.0"
    assert s.model_path == "m/model.pkl"
    assert s.scaler_path == "m/scaler.pkl"
    assert s.metrics_path == "r/metrics.json"
    assert s.params_path == "p.yaml"


def test_unknown_env_ignored(monkeypatch):
    monkeypatch.setenv("TOTALLY_UNKNOWN_VAR", "whatever")
    s = Settings(_env_file=None)
    assert not hasattr(s, "totally_unknown_var")


def test_get_settings_cache(monkeypatch):
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b
    monkeypatch.setenv("APP_VERSION", "9.9.9")
    get_settings.cache_clear()
    c = get_settings()
    assert c.app_version == "9.9.9"
    get_settings.cache_clear()