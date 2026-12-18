"""Generate synthetic robot telemetry, train anomaly and RUL MLPs, export to ONNX and benchmark.

Run from the repository root:

    python scripts/train.py

Outputs written to ``artifacts/``:
    anomaly_model.onnx        float32 MLPClassifier (anomaly probability)
    rul_model.onnx            float32 MLPRegressor (remaining useful life, hours)
    anomaly_model.int8.onnx   dynamically quantised anomaly model
    rul_model.int8.onnx       dynamically quantised RUL model
    metadata.json             model card, feature order, threshold and metrics
    benchmark.json            float32 vs int8 accuracy and CPU latency comparison

The dataset is fully synthetic and deterministic (fixed seed). It is designed so the
service has a realistic, non-trivial signal: gradual wear raises temperature,
current and vibration while lowering battery, and injected faults (thermal,
overcurrent, bearing, battery collapse) overlap the wear distribution.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import to_onnx

FEATURES = ["temperature_c", "current_a", "vibration_mm_s", "battery_pct"]
MAX_RUL_HOURS = 240.0
SEED = 42
N_TOTAL = 8000
N_TRAIN = 5600
N_VAL = 1200
MODEL_VERSION = "0.1.0"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def generate_dataset(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return features, anomaly labels and RUL hours (float32)."""

    wear = rng.uniform(0.0, 1.0, size=n)  # 0 = new, 1 = end of life
    temperature = 28.0 + 38.0 * wear + rng.normal(0.0, 2.5, size=n)
    current = 2.0 + 3.0 * wear + rng.normal(0.0, 0.35, size=n)
    vibration = 0.8 + 4.5 * wear + rng.normal(0.0, 0.35, size=n)
    battery = 95.0 - 55.0 * wear + rng.normal(0.0, 2.5, size=n)

    rul = (1.0 - wear) * MAX_RUL_HOURS + rng.normal(0.0, 3.0, size=n)

    # Inject faults for ~18% of samples. Fault severity shortens RUL.
    is_faulty = rng.random(size=n) < 0.18
    fault_type = rng.integers(0, 4, size=n)
    severity = rng.uniform(0.25, 1.0, size=n)

    thermal = is_faulty & (fault_type == 0)
    overcurrent = is_faulty & (fault_type == 1)
    bearing = is_faulty & (fault_type == 2)
    battery_collapse = is_faulty & (fault_type == 3)

    temperature[thermal] += 18.0 + 42.0 * severity[thermal]
    current[overcurrent] += 6.0 + 14.0 * severity[overcurrent]
    vibration[bearing] += 7.0 + 14.0 * severity[bearing]
    battery[battery_collapse] -= 35.0 + 55.0 * severity[battery_collapse]

    rul[is_faulty] -= 40.0 + 140.0 * severity[is_faulty]

    temperature = np.clip(temperature, -40.0, 200.0)
    current = np.clip(current, 0.0, 100.0)
    vibration = np.clip(vibration, 0.0, 100.0)
    battery = np.clip(battery, 0.0, 100.0)
    rul = np.clip(rul, 0.0, MAX_RUL_HOURS)

    features = np.column_stack([temperature, current, vibration, battery]).astype(np.float32)
    return features, is_faulty.astype(np.int64), rul.astype(np.float32)


def probability_output_name(model: onnx.ModelProto) -> str:
    """Pick the ONNX graph output that holds class probabilities."""

    names = [output.name for output in model.graph.output]
    for candidate in ("probabilities", "probability_tensor", "output_probability"):
        if candidate in names:
            return candidate
    # Fallback: the output whose last dimension is 2.
    for output in model.graph.output:
        dims = output.type.tensor_type.shape.dim
        if len(dims) >= 2 and dims[-1].dim_value == 2:
            return output.name
    raise RuntimeError(f"Could not identify probability output in {names}")


def regression_output_name(model: onnx.ModelProto) -> str:
    """Pick the single numeric output of the regressor graph."""

    for output in model.graph.output:
        dims = output.type.tensor_type.shape.dim
        if len(dims) == 2 and dims[-1].dim_value == 1:
            return output.name
    return model.graph.output[0].name


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int64)
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "threshold": round(float(threshold), 4),
    }


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    predictions = np.clip(predictions, 0.0, MAX_RUL_HOURS)
    return {
        "mae_hours": round(float(mean_absolute_error(targets, predictions)), 3),
        "rmse_hours": round(float(np.sqrt(mean_squared_error(targets, predictions))), 3),
        "r2": round(float(r2_score(targets, predictions)), 4),
    }


def calibrate_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose the threshold that maximises F1 on the validation split."""

    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        candidate = f1_score(labels, (scores >= threshold).astype(np.int64), zero_division=0)
        if candidate > best_f1:
            best_f1 = float(candidate)
            best_threshold = float(threshold)
    return best_threshold


def run_onnx(session: ort.InferenceSession, output_name: str, matrix: np.ndarray) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    return np.asarray(session.run([output_name], {input_name: matrix})[0])


def latency_stats(callable_fn, warmup: int = 30, iterations: int = 300) -> dict[str, float]:
    for _ in range(warmup):
        callable_fn()
    timings = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        started = time.perf_counter()
        callable_fn()
        timings[index] = (time.perf_counter() - started) * 1000.0
    return {
        "iterations": iterations,
        "median_ms": round(float(np.percentile(timings, 50)), 3),
        "p95_ms": round(float(np.percentile(timings, 95)), 3),
        "p99_ms": round(float(np.percentile(timings, 99)), 3),
        "mean_ms": round(float(np.mean(timings)), 3),
    }


def make_sessions(path: Path, threads: int = 1) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def main() -> None:
    rng = np.random.default_rng(SEED)
    features, labels, rul = generate_dataset(N_TOTAL, rng)

    x_train, y_train = features[:N_TRAIN], labels[:N_TRAIN]
    rul_train = rul[:N_TRAIN]
    x_val, y_val = features[N_TRAIN : N_TRAIN + N_VAL], labels[N_TRAIN : N_TRAIN + N_VAL]
    x_test, y_test = features[N_TRAIN + N_VAL :], labels[N_TRAIN + N_VAL :]
    rul_test = rul[N_TRAIN + N_VAL :]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"training anomaly classifier on {len(x_train)} samples...")
    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    alpha=1e-3,
                    learning_rate_init=2e-3,
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=SEED,
                ),
            ),
        ]
    )
    classifier.fit(x_train, y_train)
    val_scores = classifier.predict_proba(x_val)[:, 1]
    threshold = calibrate_threshold(y_val, val_scores)
    print(f"  calibrated threshold={threshold:.3f} validation_f1={f1_score(y_val, val_scores >= threshold):.4f}")

    print(f"training RUL regressor on {len(x_train)} samples...")
    regressor = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    alpha=1e-3,
                    learning_rate_init=2e-3,
                    max_iter=800,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=SEED,
                ),
            ),
        ]
    )
    regressor.fit(x_train, rul_train)

    # Export to ONNX with the probability tensor exposed (no ZipMap).
    anomaly_proto = to_onnx(
        classifier,
        x_train[:1],
        options={id(classifier.named_steps["mlp"]): {"zipmap": False}},
        target_opset=17,
    )
    rul_proto = to_onnx(regressor, x_train[:1], target_opset=17)
    anomaly_prob_output = probability_output_name(anomaly_proto)
    rul_output = regression_output_name(rul_proto)

    anomaly_path = ARTIFACTS_DIR / "anomaly_model.onnx"
    rul_path = ARTIFACTS_DIR / "rul_model.onnx"
    onnx.save(anomaly_proto, anomaly_path)
    onnx.save(rul_proto, rul_path)

    # Dynamic int8 quantisation of both models.
    anomaly_int8_path = ARTIFACTS_DIR / "anomaly_model.int8.onnx"
    rul_int8_path = ARTIFACTS_DIR / "rul_model.int8.onnx"
    quantize_dynamic(str(anomaly_path), str(anomaly_int8_path), weight_type=QuantType.QUInt8)
    quantize_dynamic(str(rul_path), str(rul_int8_path), weight_type=QuantType.QUInt8)

    # Float32 ONNX inference and parity checks against scikit-learn.
    anomaly_session = make_sessions(anomaly_path)
    rul_session = make_sessions(rul_path)

    class_input = anomaly_session.get_inputs()[0].name
    rul_input = rul_session.get_inputs()[0].name

    def anomaly_scores(session: ort.InferenceSession, matrix: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(
            session.run([anomaly_prob_output], {class_input: matrix.astype(np.float32)})[0], dtype=np.float64
        )
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        return probabilities.reshape(-1)

    def rul_predictions(session: ort.InferenceSession, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(
            session.run([rul_output], {rul_input: matrix.astype(np.float32)})[0], dtype=np.float64
        )
        return np.clip(values.reshape(-1), 0.0, MAX_RUL_HOURS)

    test_scores = anomaly_scores(anomaly_session, x_test)
    test_rul = rul_predictions(rul_session, x_test)

    sklearn_scores = classifier.predict_proba(x_test)[:, 1]
    sklearn_rul = np.clip(regressor.predict(x_test), 0.0, MAX_RUL_HOURS)
    parity = {
        "anomaly_score_max_abs_diff": round(float(np.max(np.abs(test_scores - sklearn_scores))), 8),
        "rul_max_abs_diff_hours": round(float(np.max(np.abs(test_rul - sklearn_rul))), 6),
    }
    print(f"ONNX parity: {parity}")

    anomaly_metrics = classification_metrics(y_test, test_scores, threshold)
    rul_metrics = regression_metrics(rul_test, test_rul)

    # Int8 accuracy and latency benchmark.
    anomaly_int8_session = make_sessions(anomaly_int8_path)
    rul_int8_session = make_sessions(rul_int8_path)
    int8_scores = anomaly_scores(anomaly_int8_session, x_test)
    int8_rul = rul_predictions(rul_int8_session, x_test)
    int8_anomaly_metrics = classification_metrics(y_test, int8_scores, threshold)
    int8_rul_metrics = regression_metrics(rul_test, int8_rul)

    sample = x_test[:1].astype(np.float32)
    batch = x_test[:32].astype(np.float32)

    def bundle_call(anomaly_sess: ort.InferenceSession, rul_sess: ort.InferenceSession, matrix: np.ndarray) -> None:
        anomaly_sess.run([anomaly_prob_output], {class_input: matrix})
        rul_sess.run([rul_output], {rul_input: matrix})

    print("benchmarking float32 vs int8 CPU latency...")
    fp32_single = latency_stats(lambda: bundle_call(anomaly_session, rul_session, sample))
    int8_single = latency_stats(lambda: bundle_call(anomaly_int8_session, rul_int8_session, sample))
    fp32_batch = latency_stats(lambda: bundle_call(anomaly_session, rul_session, batch), iterations=150)
    int8_batch = latency_stats(lambda: bundle_call(anomaly_int8_session, rul_int8_session, batch), iterations=150)

    benchmark = {
        "model_version": MODEL_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "onnx": onnx.__version__,
            "threads": 1,
        },
        "test_samples": int(len(x_test)),
        "models": {
            "float32": {
                "anomaly_bytes": anomaly_path.stat().st_size,
                "rul_bytes": rul_path.stat().st_size,
                "anomaly": anomaly_metrics,
                "rul": rul_metrics,
                "latency_single_ms": fp32_single,
                "latency_batch32_ms": fp32_batch,
            },
            "int8_dynamic": {
                "anomaly_bytes": anomaly_int8_path.stat().st_size,
                "rul_bytes": rul_int8_path.stat().st_size,
                "anomaly": int8_anomaly_metrics,
                "rul": int8_rul_metrics,
                "latency_single_ms": int8_single,
                "latency_batch32_ms": int8_batch,
            },
        },
    }

    metadata = {
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": {
            "scikit_learn": __import__("sklearn").__version__,
            "skl2onnx": __import__("skl2onnx").__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "features": FEATURES,
        "max_rul_hours": MAX_RUL_HOURS,
        "anomaly": {
            "onnx_file": anomaly_path.name,
            "quantized_onnx_file": anomaly_int8_path.name,
            "probability_output": anomaly_prob_output,
            "threshold": round(float(threshold), 4),
            "metrics": anomaly_metrics,
        },
        "rul": {
            "onnx_file": rul_path.name,
            "quantized_onnx_file": rul_int8_path.name,
            "output_name": rul_output,
            "clip_min_hours": 0.0,
            "clip_max_hours": MAX_RUL_HOURS,
            "metrics": rul_metrics,
        },
        "training": {
            "seed": SEED,
            "dataset": "synthetic-telemetry-v1",
            "total_samples": N_TOTAL,
            "train_samples": N_TRAIN,
            "validation_samples": N_VAL,
            "test_samples": int(len(x_test)),
            "feature_order": FEATURES,
            "onnx_parity": parity,
            "dataset_notes": (
                "Deterministic synthetic telemetry with gradual wear and four injected "
                "fault modes (thermal, overcurrent, bearing vibration, battery collapse)."
            ),
        },
    }

    (ARTIFACTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (ARTIFACTS_DIR / "benchmark.json").write_text(
        json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps({"anomaly": anomaly_metrics, "rul": rul_metrics}, indent=2))
    print(
        "latency single-sample median ms: "
        f"fp32={fp32_single['median_ms']:.3f} int8={int8_single['median_ms']:.3f}"
    )
    print(
        "model bytes: "
        f"fp32={anomaly_path.stat().st_size + rul_path.stat().st_size} "
        f"int8={anomaly_int8_path.stat().st_size + rul_int8_path.stat().st_size}"
    )
    print(f"artifacts written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
