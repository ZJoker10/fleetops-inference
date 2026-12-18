"""Pydantic request and response contracts for the inference API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

FEATURE_ORDER: tuple[str, ...] = (
    "temperature_c",
    "current_a",
    "vibration_mm_s",
    "battery_pct",
)


class TelemetryFeatures(BaseModel):
    """Raw sensor features extracted from a robot telemetry sample."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "temperature_c": 48.2,
                "current_a": 4.1,
                "vibration_mm_s": 2.3,
                "battery_pct": 82.0,
            }
        },
    )

    temperature_c: float = Field(ge=-40.0, le=200.0, description="Motor/joint temperature in Celsius")
    current_a: float = Field(ge=0.0, le=100.0, description="Actuator current draw in Amperes")
    vibration_mm_s: float = Field(ge=0.0, le=100.0, description="RMS vibration in millimetres per second")
    battery_pct: float = Field(ge=0.0, le=100.0, description="Battery state of charge in percent")

    def as_vector(self) -> tuple[float, float, float, float]:
        """Return the feature vector in :data:`FEATURE_ORDER`."""

        return (self.temperature_c, self.current_a, self.vibration_mm_s, self.battery_pct)


class PredictRequest(TelemetryFeatures):
    """Single prediction request; ``device_id`` is optional context echoed in the response."""

    device_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional caller-side device identifier, echoed in the response",
    )


class BatchPredictRequest(BaseModel):
    """Batch prediction request (bounded at runtime by ``max_batch_size``)."""

    model_config = ConfigDict(extra="forbid")

    samples: list[TelemetryFeatures] = Field(min_length=1, description="Non-empty list of telemetry samples")


class AnomalyPrediction(BaseModel):
    """Binary anomaly decision with the calibrated model probability."""

    is_anomaly: bool
    score: float = Field(ge=0.0, le=1.0, description="Probability that the sample is faulty")
    threshold: float = Field(ge=0.0, le=1.0, description="Decision threshold applied to the score")


class RulPrediction(BaseModel):
    """Remaining useful life estimate."""

    hours: float = Field(ge=0.0, description="Predicted remaining useful life in hours")
    health_pct: float = Field(ge=0.0, le=100.0, description="Remaining life as a percentage of maximum service life")


class PredictionResponse(BaseModel):
    """Prediction result for one telemetry sample."""

    device_id: str | None = None
    anomaly: AnomalyPrediction
    rul: RulPrediction
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Prediction results for a batch, in request order."""

    predictions: list[PredictionResponse]
    model_version: str


class ModelInfoResponse(BaseModel):
    """Artifact metadata and offline evaluation metrics."""

    model_version: str
    created_at: str
    features: list[str]
    max_rul_hours: float
    anomaly: dict[str, Any]
    rul: dict[str, Any]
    training: dict[str, Any]
