"""Configuration centralisée (variables d'environnement / fichier .env)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_version: str = "1.1.0"
    # Exemple : mysql+pymysql://mlops_app:motdepasse@localhost:3306/creditrisk?charset=utf8mb4
    database_url: str = "sqlite:///./creditrisk.db"
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10
    # Origines autorisées, séparées par des virgules (jamais "*" avec credentials)
    cors_origins: str = "http://localhost:3000"

    model_path: str = "models/model.pkl"
    scaler_path: str = "models/scaler.pkl"
    metrics_path: str = "reports/metrics.json"
    params_path: str = "params.yaml"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
