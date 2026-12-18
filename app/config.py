"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Environment variables use the ``FLEETOPS_INFERENCE_`` prefix, e.g.
    ``FLEETOPS_INFERENCE_API_KEY`` and ``FLEETOPS_INFERENCE_ARTIFACTS_DIR``.
    """

    model_config = SettingsConfigDict(
        env_prefix="FLEETOPS_INFERENCE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: str = Field(default="dev-inference-key-change-me", min_length=8)
    artifacts_dir: Path = Field(default=Path("artifacts"))
    ort_threads: int = Field(default=1, ge=1, le=64)
    max_batch_size: int = Field(default=64, ge=1, le=1024)
    anomaly_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""

    return Settings()
