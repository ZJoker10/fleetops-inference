# FleetOps Inference

[![CI](https://github.com/ZJoker10/fleetops-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/ZJoker10/fleetops-inference/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?logo=fastapi&logoColor=white)](app/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32-005CED?logo=onnx&logoColor=white)](scripts/train.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](scripts/train.py)

**FleetOps suite:** [Backend](https://github.com/ZJoker10/fleetops-backend) · [Infrastructure](https://github.com/ZJoker10/fleetops-infra) · **Inference**

FastAPI microservice for **robot telemetry anomaly detection** and **Remaining Useful Life (RUL) estimation**. Models are trained in scikit-learn, exported to ONNX, and served with ONNX Runtime on CPU.

**Highlights**

- **99.57% anomaly F1 / 6.34 h RUL MAE** on a deterministic 1,200-sample held-out synthetic test split.
- **Sub-millisecond CPU inference** (0.012 ms median for both models combined) with ONNX parity to scikit-learn at `1.2e-7`.
- **Production-minded API**: constant-time API-key auth, bounded batch endpoint, readiness/liveness probes, Prometheus metrics, non-root Docker image.
- **Reproducible end to end** — one command generates data, trains, exports ONNX, benchmarks float32 vs int8 dynamic quantisation and writes the model card.

Part of the FleetOps portfolio suite:

- **A — [`fleetops-backend`](https://github.com/ZJoker10/fleetops-backend)**: Spring Boot fleet/telemetry/alert API
- **B — [`fleetops-infra`](https://github.com/ZJoker10/fleetops-infra)**: Docker Compose stack, Caddy edge, monitoring, backups, Ansible, CI
- **C — `fleetops-inference`** (this repo): Python ML inference service

> This service is standalone in v0.1.0. Wiring it into the backend alert pipeline is planned as a follow-up.

## How it works

```mermaid
graph TD
    subgraph Offline["Offline: scripts/train.py"]
        SYN["Synthetic telemetry generator\n(wear + 4 fault modes)"] --> SPLIT["Train / validation / test split"]
        SPLIT --> CLS["Anomaly MLP classifier\n+ StandardScaler"]
        SPLIT --> REG["RUL MLP regressor\n+ StandardScaler"]
        CLS --> ONNXFP32["anomaly_model.onnx\nfloat32"]
        REG --> ONNXFP32B["rul_model.onnx\nfloat32"]
        ONNXFP32 --> Q1["quantize_dynamic int8"]
        ONNXFP32B --> Q2["quantize_dynamic int8"]
        ONNXFP32 --> META["metadata.json\nthreshold + metrics"]
        ONNXFP32B --> META
        ONNXFP32 --> BENCH["benchmark.json\nfp32 vs int8 latency/accuracy"]
    end

    subgraph Online["Online: FastAPI + ONNX Runtime"]
        REQ["POST /v1/predict\nPOST /v1/predict/batch\n(X-API-Key)"] --> AUTH["API key check\n(constant-time compare)"]
        AUTH --> VALID["Pydantic validation\n+ batch bound"]
        VALID --> ANOM["anomaly_model.onnx"]
        VALID --> RUL["rul_model.onnx"]
        ANOM --> RES["PredictionResponse"]
        RUL --> RES
        RES --> METRICS["Prometheus /metrics"]
    end

    META -. "loaded at startup" .-> Online
    ONNXFP32 -. "runtime artifact" .-> ANOM
    ONNXFP32B -. "runtime artifact" .-> RUL

    classDef Primary fill:#00ffff,color:#000,stroke:#080d1a
    classDef Gateway fill:#ee82ff,color:#fff,stroke:#080d1a
    classDef DataLayer fill:#ff1493,color:#fff,stroke:#080d1a
    classDef External fill:#444,color:#ccc,stroke:#666

    class CLS,REG,ONNXFP32,ONNXFP32B,Q1,Q2,META,BENCH,ANOM,RUL,RES,METRICS Primary
    class REQ,AUTH,VALID Gateway
    class SYN,SPLIT DataLayer
```

### Model design

- **Features** (fixed order): `temperature_c`, `current_a`, `vibration_mm_s`, `battery_pct`.
- **Synthetic dataset** (deterministic, seed 42, 8,000 samples): gradual wear raises temperature/current/vibration and lowers battery; ~18% of samples receive one of four overlapping faults (thermal, overcurrent, bearing vibration, battery collapse) that also shorten RUL.
- **Anomaly model**: `StandardScaler → MLPClassifier(32, 16)`; decision threshold is calibrated on the validation split to maximise F1, then stored in `metadata.json`.
- **RUL model**: `StandardScaler → MLPRegressor(32, 16)`, predictions clipped to `[0, 240]` hours; `health_pct = hours / 240 * 100`.
- **Export**: `skl2onnx` with `zipmap=False` so the anomaly probability tensor is a plain float32 ONNX output. MNIST-style dynamic quantisation (`QUInt8`) is benchmarked and stored, but **float32 artifacts are served by default** because the quantised models are not faster or smaller at this model size (see [Benchmark](#benchmark)).

## Results

Artifacts were generated on 2026-12-18 with Python 3.12.3, scikit-learn 1.9.0, skl2onnx 1.21.0, onnx 1.24.0, onnxruntime 1.32.0 (CPU, `intra_op_num_threads=1`), evaluated on the 1,200-sample held-out test split.

| Metric | Value |
|---|---|
| Anomaly accuracy | 0.9983 |
| Anomaly precision | 0.9957 |
| Anomaly recall | 0.9957 |
| Anomaly F1 | 0.9957 |
| Anomaly ROC AUC | 1.0000 |
| Calibrated threshold | 0.10 |
| RUL MAE | 6.34 hours |
| RUL RMSE | 8.35 hours |
| RUL R² | 0.9875 |
| ONNX vs scikit-learn max abs diff (anomaly score) | 1.2e-7 |
| ONNX vs scikit-learn max abs diff (RUL hours) | 3.1e-5 |

### Benchmark

Scripted latency measures **both models** end to end with ONNX Runtime `CPUExecutionProvider`, 1 thread, after warm-up. Values are milliseconds per call.

| Metric | float32 | int8 dynamic |
|---|---|---|
| Combined model size | 8,088 bytes | 8,836 bytes |
| Single-sample median / p95 | 0.012 / 0.013 ms | 0.013 / 0.017 ms |
| Batch-32 median / p95 | 0.015 / 0.019 ms | 0.016 / 0.017 ms |
| Anomaly F1 | 0.9957 | 0.9957 |
| RUL MAE (hours) | 6.337 | 6.385 |

**Takeaway:** dynamic int8 quantisation preserves predictive quality (RUL MAE +0.05 h) but adds scale/zero-point overhead without speeding up or shrinking these tiny (~4 KB) MLPs, so the service loads the float32 artifacts. For larger models the same scripted benchmark can be rerun and the quantised files switched in.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 1. Train, export and benchmark (reproducible, ~10 s on CPU)
python scripts/train.py

# 2. Run tests
python -m pytest -q

# 3. Serve
export FLEETOPS_INFERENCE_API_KEY=dev-inference-key-change-me
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

OpenAPI docs: <http://127.0.0.1:8000/docs>. The docs are served without an API key for developer convenience; lock down `/docs` and `/openapi.json` at your ingress in production.

### Docker

```bash
docker build -t fleetops-inference:local .
docker run --rm -p 8000:8000 \
  -e FLEETOPS_INFERENCE_API_KEY=dev-inference-key-change-me \
  fleetops-inference:local
```

The image is a single `python:3.12-slim` runtime stage, runs as non-root UID 10001, exposes a `HEALTHCHECK` against `/readyz`, and expects `artifacts/` to be present in the build context (already generated and committed).

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/healthz` | none | Liveness probe (`{"status":"ok"}`) |
| `GET` | `/readyz` | none | Readiness + loaded `model_version` (503 if artifacts not loaded) |
| `GET` | `/metrics` | none | Prometheus text exposition |
| `POST` | `/v1/predict` | `X-API-Key` | Anomaly + RUL for one telemetry sample |
| `POST` | `/v1/predict/batch` | `X-API-Key` | Same, up to `FLEETOPS_INFERENCE_MAX_BATCH_SIZE` samples (default 64; 413 if exceeded) |
| `GET` | `/v1/models` | `X-API-Key` | Model version, feature order, threshold, offline metrics |
| `GET` | `/docs`, `/openapi.json` | none | Interactive schema |

### Walkthrough

```bash
KEY=dev-inference-key-change-me
BASE=http://127.0.0.1:8000

curl -s "$BASE/readyz"

# Anomalous sample (overheating + vibration + battery collapse)
curl -s -X POST "$BASE/v1/predict" \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"device_id":"robot-07","temperature_c":132.5,"current_a":18.0,"vibration_mm_s":14.2,"battery_pct":8.0}'
# {"device_id":"robot-07","anomaly":{"is_anomaly":true,"score":0.99634,"threshold":0.1},
#  "rul":{"hours":3.346,"health_pct":1.39},"model_version":"0.1.0"}

# Healthy sample
curl -s -X POST "$BASE/v1/predict" \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"temperature_c":42.0,"current_a":3.4,"vibration_mm_s":2.1,"battery_pct":78.0}'
# {"device_id":null,"anomaly":{"is_anomaly":false,"score":0.008028,"threshold":0.1},
#  "rul":{"hours":159.605,"health_pct":66.5},"model_version":"0.1.0"}

# Batch
curl -s -X POST "$BASE/v1/predict/batch" \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"samples":[
        {"temperature_c":42.0,"current_a":3.4,"vibration_mm_s":2.1,"battery_pct":78.0},
        {"temperature_c":132.5,"current_a":18.0,"vibration_mm_s":14.2,"battery_pct":8.0}
      ]}'

# Model card and metrics
curl -s -H "X-API-Key: $KEY" "$BASE/v1/models"
curl -s "$BASE/metrics" | grep ^fleetops_inference_
```

Missing or wrong `X-API-Key` returns `401` with `WWW-Authenticate: ApiKey`. Input validation errors return `422`; batch overflow returns `413`.

### Configuration

All settings use the `FLEETOPS_INFERENCE_` environment prefix (or `.env`):

| Variable | Default | Description |
|---|---|---|
| `FLEETOPS_INFERENCE_API_KEY` | `dev-inference-key-change-me` | Static API key; replace in production |
| `FLEETOPS_INFERENCE_ARTIFACTS_DIR` | `artifacts` | Directory containing `metadata.json` and ONNX files |
| `FLEETOPS_INFERENCE_ORT_THREADS` | `1` | ONNX Runtime intra-op threads |
| `FLEETOPS_INFERENCE_MAX_BATCH_SIZE` | `64` | Maximum samples per batch request |
| `FLEETOPS_INFERENCE_ANOMALY_THRESHOLD` | unset | Override calibrated threshold at load time |
| `FLEETOPS_INFERENCE_LOG_LEVEL` | `INFO` | Logging level |

### Prometheus metrics

- `fleetops_inference_requests_total{endpoint,method,status}`
- `fleetops_inference_request_latency_seconds{endpoint}`
- `fleetops_inference_predictions_total{result="anomaly|normal"}`
- `fleetops_inference_anomaly_score` (histogram)
- `fleetops_inference_rul_hours` (histogram)
- `fleetops_inference_model_info{model_version,anomaly_threshold,features}`

Endpoint labels are bounded to known paths (`other` for anything else) to avoid cardinality blow-up.

## Tests

`pytest` (17 tests, 0.48 s) covers health/readiness, API-key auth on all protected routes, single and batch prediction shape/order/consistency, anomaly and non-anomaly behavior on representative samples, Pydantic range/extra-field validation, batch limit handling, `/v1/models` vs artifact metadata, Prometheus exposition, and the OpenAPI contract.

```text
17 passed in 0.48s
```

## Project layout

```text
fleetops-inference/
├── app/
│   ├── main.py        # FastAPI routes, auth dependency, metrics middleware, lifespan
│   ├── model.py       # ModelBundle: ONNX session loading, validation, batch inference
│   ├── schemas.py     # Pydantic request/response models + feature order
│   ├── config.py      # pydantic-settings configuration
│   └── metrics.py     # Prometheus metric definitions
├── artifacts/         # Generated by scripts/train.py (committed for reproducible Docker builds)
├── scripts/train.py   # Synthetic data, training, ONNX export, int8 quantisation, benchmark
├── tests/             # pytest suite
├── Dockerfile
├── requirements*.txt
├── .github/workflows/ci.yml
└── README.md
```

## Design decisions & limitations

- **Static API key, not JWT**: inference is intended for service-to-service calls from the backend/edge; the key is compared in constant time. Rotate via environment; mTLS/OAuth can be added at the ingress.
- **Synthetic data only**: metrics are on a deterministic synthetic distribution and do not represent field performance. Real deployment requires retraining on labelled fleet telemetry and drift monitoring.
- **CPU ONNX Runtime only**: no GPU execution provider is bundled; the models are small enough that CPU latency is sub-millisecond per sample (excluding HTTP overhead).
- **No batching queue**: `/v1/predict/batch` runs one vectorised forward pass; there is no dynamic request coalescing or async queue.
- **Deterministic model versioning**: `MODEL_VERSION = "0.1.0"` is stored in `metadata.json` and echoed in every prediction; a real registry would key artifacts by content hash.
- **Skipped in this iteration**: integration with `fleetops-backend` alert evaluation, authentication via backend-issued JWTs, model drift metrics, Kubernetes manifests (infra uses Docker Compose in repo B).
