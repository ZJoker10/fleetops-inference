"""FastAPI application for FleetOps anomaly detection and RUL inference."""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings, get_settings
from .metrics import (
    ANOMALY_SCORE,
    MODEL_INFO,
    PREDICTION_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    RUL_HOURS,
)
from .model import ModelBundle, RawPrediction
from .schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    ModelInfoResponse,
    PredictionResponse,
    PredictRequest,
)

logger = logging.getLogger("fleetops.inference")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_KNOWN_ENDPOINTS = frozenset(
    {"/healthz", "/readyz", "/v1/predict", "/v1/predict/batch", "/v1/models", "/docs", "/openapi.json"}
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model artifacts at startup and release them at shutdown."""

    settings = get_settings()
    logger.setLevel(settings.log_level.upper())
    bundle = ModelBundle.load(
        settings.artifacts_dir,
        anomaly_threshold=settings.anomaly_threshold,
        ort_threads=settings.ort_threads,
    )
    app.state.bundle = bundle
    MODEL_INFO.info(
        {
            "model_version": bundle.model_version,
            "features": ",".join(bundle.metadata["features"]),
            "anomaly_threshold": f"{bundle.threshold:.2f}",
        }
    )
    logger.info(
        "loaded models version=%s artifacts=%s threads=%s",
        bundle.model_version,
        settings.artifacts_dir,
        settings.ort_threads,
    )
    try:
        yield
    finally:
        app.state.bundle = None


app = FastAPI(
    title="FleetOps Inference",
    version=__version__,
    description=(
        "Anomaly detection and Remaining Useful Life (RUL) inference for robot telemetry. "
        "Models are exported to ONNX and served with ONNX Runtime."
    ),
    lifespan=lifespan,
)


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    settings: Settings = Depends(get_settings),
) -> None:
    """Reject requests without a valid static API key."""

    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def get_bundle(request: Request) -> ModelBundle:
    """Return the loaded model bundle or fail with 503 when not ready."""

    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Models are not loaded")
    return bundle


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Record request counts and latency for a bounded set of endpoint labels."""

    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        if request.url.path != "/metrics":
            endpoint = request.url.path if request.url.path in _KNOWN_ENDPOINTS else "other"
            REQUEST_COUNT.labels(endpoint=endpoint, method=request.method, status=str(status_code)).inc()
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - started)


def _to_response(raw: RawPrediction, bundle: ModelBundle, device_id: str | None = None) -> PredictionResponse:
    is_anomaly = raw.anomaly_score >= bundle.threshold
    PREDICTION_COUNT.labels(result="anomaly" if is_anomaly else "normal").inc()
    ANOMALY_SCORE.observe(raw.anomaly_score)
    RUL_HOURS.observe(raw.rul_hours)
    health_pct = min(100.0, max(0.0, raw.rul_hours / bundle.max_rul_hours * 100.0))
    return PredictionResponse(
        device_id=device_id,
        anomaly={
            "is_anomaly": is_anomaly,
            "score": round(raw.anomaly_score, 6),
            "threshold": bundle.threshold,
        },
        rul={
            "hours": round(raw.rul_hours, 3),
            "health_pct": round(health_pct, 2),
        },
        model_version=bundle.model_version,
    )


@app.get("/healthz", tags=["operations"], summary="Liveness probe")
async def healthz() -> dict[str, str]:
    """Return 200 while the process is running."""

    return {"status": "ok"}


@app.get("/readyz", tags=["operations"], summary="Readiness probe")
async def readyz(request: Request) -> JSONResponse:
    """Return 200 only after model artifacts have been loaded."""

    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse(status_code=200, content={"status": "ready", "model_version": bundle.model_version})


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    """Prometheus text exposition endpoint."""

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/v1/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(require_api_key)],
    tags=["predictions"],
    summary="Predict anomaly and RUL for one telemetry sample",
)
async def predict(payload: PredictRequest, request: Request) -> PredictionResponse:
    """Run anomaly detection and RUL regression on one telemetry sample."""

    bundle = get_bundle(request)
    raw = (await run_in_threadpool(bundle.predict_batch, [payload]))[0]
    return _to_response(raw, bundle, payload.device_id)


@app.post(
    "/v1/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(require_api_key)],
    tags=["predictions"],
    summary="Predict anomaly and RUL for a batch of telemetry samples",
)
async def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictionResponse:
    """Run both models once over a bounded batch of samples."""

    settings = get_settings()
    if len(payload.samples) > settings.max_batch_size:
        raise HTTPException(
            status_code=413,
            detail=f"Batch of {len(payload.samples)} exceeds max_batch_size={settings.max_batch_size}",
        )
    bundle = get_bundle(request)
    raws = await run_in_threadpool(bundle.predict_batch, payload.samples)
    return BatchPredictionResponse(
        predictions=[_to_response(raw, bundle) for raw in raws],
        model_version=bundle.model_version,
    )


@app.get(
    "/v1/models",
    response_model=ModelInfoResponse,
    dependencies=[Depends(require_api_key)],
    tags=["models"],
    summary="Model version and offline evaluation metrics",
)
async def model_info(request: Request) -> ModelInfoResponse:
    """Expose artifact metadata and metrics recorded during training."""

    bundle = get_bundle(request)
    return ModelInfoResponse.model_validate(bundle.metadata)
