"""Prometheus metrics for the inference service."""

from __future__ import annotations

from prometheus_client import Counter, Histogram, Info

REQUEST_COUNT = Counter(
    "fleetops_inference_requests_total",
    "HTTP requests handled by the inference service",
    ["endpoint", "method", "status"],
)
REQUEST_LATENCY = Histogram(
    "fleetops_inference_request_latency_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
)
PREDICTION_COUNT = Counter(
    "fleetops_inference_predictions_total",
    "Individual predictions served, labelled by anomaly decision",
    ["result"],
)
ANOMALY_SCORE = Histogram(
    "fleetops_inference_anomaly_score",
    "Distribution of predicted anomaly probabilities",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
RUL_HOURS = Histogram(
    "fleetops_inference_rul_hours",
    "Distribution of predicted remaining useful life in hours",
    buckets=(0.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 168.0, 200.0, 240.0),
)
MODEL_INFO = Info(
    "fleetops_inference_model",
    "Loaded model version and feature metadata",
)
