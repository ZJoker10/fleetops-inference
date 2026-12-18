"""API contract, auth, validation, model behavior and metrics tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
API_KEY = "test-api-key-12345"
HEADERS = {"X-API-Key": API_KEY}

NORMAL_SAMPLE = {
    "device_id": "robot-01",
    "temperature_c": 42.0,
    "current_a": 3.4,
    "vibration_mm_s": 2.1,
    "battery_pct": 78.0,
}

FAULTY_SAMPLE = {
    "device_id": "robot-02",
    "temperature_c": 145.0,
    "current_a": 22.0,
    "vibration_mm_s": 16.0,
    "battery_pct": 4.0,
}


def test_health_and_readiness(api_client):
    health = api_client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ready = api_client.get("/readyz")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["model_version"] == "0.1.0"


def test_prediction_requires_valid_api_key(api_client):
    assert api_client.post("/v1/predict", json=NORMAL_SAMPLE).status_code == 401
    wrong = api_client.post("/v1/predict", json=NORMAL_SAMPLE, headers={"X-API-Key": "wrong-key"})
    assert wrong.status_code == 401
    assert wrong.headers.get("www-authenticate") == "ApiKey"

    assert api_client.post("/v1/predict/batch", json={"samples": [NORMAL_SAMPLE]}).status_code == 401
    assert api_client.get("/v1/models").status_code == 401


def test_predict_normal_sample(api_client):
    response = api_client.post("/v1/predict", json=NORMAL_SAMPLE, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()

    assert body["device_id"] == "robot-01"
    assert body["model_version"] == "0.1.0"
    anomaly = body["anomaly"]
    rul = body["rul"]
    assert 0.0 <= anomaly["score"] <= 1.0
    assert 0.0 <= anomaly["threshold"] <= 1.0
    assert anomaly["is_anomaly"] == (anomaly["score"] >= anomaly["threshold"])
    assert 0.0 <= rul["hours"] <= 240.0
    assert 0.0 <= rul["health_pct"] <= 100.0
    assert abs(rul["health_pct"] - rul["hours"] / 240.0 * 100.0) < 0.05


def test_predict_flags_injected_fault(api_client):
    response = api_client.post("/v1/predict", json=FAULTY_SAMPLE, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["anomaly"]["is_anomaly"] is True
    assert body["anomaly"]["score"] > 0.5
    assert body["rul"]["hours"] < 120.0


def test_predict_degraded_but_normal_sample_is_not_flagged(api_client):
    sample = {
        "device_id": "robot-03",
        "temperature_c": 58.0,
        "current_a": 4.5,
        "vibration_mm_s": 4.2,
        "battery_pct": 55.0,
    }
    response = api_client.post("/v1/predict", json=sample, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["anomaly"]["is_anomaly"] is False
    assert body["rul"]["hours"] > 0.0


def test_predict_without_device_id(api_client):
    payload = {key: value for key, value in NORMAL_SAMPLE.items() if key != "device_id"}
    response = api_client.post("/v1/predict", json=payload, headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["device_id"] is None


@pytest.mark.parametrize(
    "override",
    [
        {"temperature_c": 500.0},
        {"temperature_c": -100.0},
        {"current_a": -1.0},
        {"battery_pct": 101.0},
        {"vibration_mm_s": "not-a-number"},
        {"unexpected_field": 1},
    ],
)
def test_predict_rejects_invalid_input(api_client, override):
    payload = {**NORMAL_SAMPLE, **override}
    response = api_client.post("/v1/predict", json=payload, headers=HEADERS)
    assert response.status_code == 422


def test_batch_prediction_preserves_order_and_matches_single(api_client):
    samples = [
        {key: value for key, value in NORMAL_SAMPLE.items() if key != "device_id"},
        {key: value for key, value in FAULTY_SAMPLE.items() if key != "device_id"},
        {
            "temperature_c": 50.0,
            "current_a": 2.8,
            "vibration_mm_s": 1.9,
            "battery_pct": 88.0,
        },
    ]
    batch_response = api_client.post("/v1/predict/batch", json={"samples": samples}, headers=HEADERS)
    assert batch_response.status_code == 200
    batch = batch_response.json()
    assert batch["model_version"] == "0.1.0"
    predictions = batch["predictions"]
    assert len(predictions) == len(samples)

    for sample, batched in zip(samples, predictions, strict=True):
        single = api_client.post("/v1/predict", json=sample, headers=HEADERS).json()
        assert batched["anomaly"]["score"] == pytest.approx(single["anomaly"]["score"], abs=1e-6)
        assert batched["anomaly"]["is_anomaly"] == single["anomaly"]["is_anomaly"]
        assert batched["rul"]["hours"] == pytest.approx(single["rul"]["hours"], abs=1e-3)


def test_batch_enforces_max_batch_size(api_client):
    too_many = [{k: v for k, v in NORMAL_SAMPLE.items() if k != "device_id"}] * 9
    response = api_client.post("/v1/predict/batch", json={"samples": too_many}, headers=HEADERS)
    assert response.status_code == 413
    assert "max_batch_size=8" in response.json()["detail"]

    response = api_client.post("/v1/predict/batch", json={"samples": []}, headers=HEADERS)
    assert response.status_code == 422


def test_model_info_matches_artifact_metadata(api_client):
    metadata = json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    response = api_client.get("/v1/models", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == metadata["model_version"]
    assert body["features"] == metadata["features"]
    assert body["max_rul_hours"] == metadata["max_rul_hours"]
    assert body["anomaly"]["threshold"] == metadata["anomaly"]["threshold"]
    assert body["anomaly"]["metrics"] == metadata["anomaly"]["metrics"]
    assert body["rul"]["metrics"] == metadata["rul"]["metrics"]
    assert body["training"]["dataset"] == "synthetic-telemetry-v1"


def test_prometheus_metrics_endpoint(api_client):
    api_client.post("/v1/predict", json=FAULTY_SAMPLE, headers=HEADERS)
    response = api_client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "fleetops_inference_requests_total" in text
    assert 'endpoint="/v1/predict"' in text
    assert "fleetops_inference_predictions_total" in text
    assert "fleetops_inference_model_info" in text
    assert 'model_version="0.1.0"' in text
    assert 'anomaly_threshold="0.10"' in text


def test_openapi_schema_exposes_contract(api_client):
    schema = api_client.get("/openapi.json").json()
    assert "/v1/predict" in schema["paths"]
    assert "/v1/predict/batch" in schema["paths"]
    assert "/v1/models" in schema["paths"]
    assert "PredictRequest" in schema["components"]["schemas"]
    assert "PredictionResponse" in schema["components"]["schemas"]
