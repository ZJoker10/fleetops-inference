"""Pytest fixtures: configure settings to use the trained artifacts before app startup."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


@pytest.fixture()
def api_client(monkeypatch):
    """Yield a TestClient with the model lifespan active and a known API key."""

    from fastapi.testclient import TestClient

    from app.config import get_settings
    from app.main import app

    monkeypatch.setenv("FLEETOPS_INFERENCE_ARTIFACTS_DIR", str(ARTIFACTS_DIR))
    monkeypatch.setenv("FLEETOPS_INFERENCE_API_KEY", "test-api-key-12345")
    monkeypatch.setenv("FLEETOPS_INFERENCE_MAX_BATCH_SIZE", "8")
    monkeypatch.setenv("FLEETOPS_INFERENCE_ORT_THREADS", "1")
    get_settings.cache_clear()

    with TestClient(app) as client:
        yield client

    get_settings.cache_clear()
