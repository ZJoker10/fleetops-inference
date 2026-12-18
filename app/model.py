"""ONNX Runtime model bundle for anomaly detection and RUL regression."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort

from .schemas import FEATURE_ORDER, TelemetryFeatures


@dataclass(frozen=True)
class RawPrediction:
    """Unwrapped numeric prediction for one sample."""

    anomaly_score: float
    rul_hours: float


class ModelBundle:
    """Loads exported ONNX models and metadata once and serves thread-safe inference."""

    def __init__(
        self,
        *,
        metadata: dict,
        anomaly_session: ort.InferenceSession,
        rul_session: ort.InferenceSession,
        anomaly_input: str,
        anomaly_output: str,
        rul_input: str,
        rul_output: str,
        metadata_path: Path,
    ) -> None:
        self.metadata = metadata
        self._anomaly_session = anomaly_session
        self._rul_session = rul_session
        self._anomaly_input = anomaly_input
        self._anomaly_output = anomaly_output
        self._rul_input = rul_input
        self._rul_output = rul_output
        self._metadata_path = metadata_path
        self.model_version: str = str(metadata["model_version"])
        self.threshold: float = float(metadata["anomaly"]["threshold"])
        self.max_rul_hours: float = float(metadata["max_rul_hours"])
        self.clip_min_hours: float = float(metadata["rul"].get("clip_min_hours", 0.0))
        self.clip_max_hours: float = float(metadata["rul"].get("clip_max_hours", self.max_rul_hours))

    @classmethod
    def load(
        cls,
        artifacts_dir: Path | str,
        *,
        anomaly_threshold: float | None = None,
        ort_threads: int = 1,
    ) -> "ModelBundle":
        """Load artifacts from disk and validate schema compatibility."""

        directory = Path(artifacts_dir)
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if tuple(metadata.get("features", ())) != FEATURE_ORDER:
            raise ValueError(
                f"Artifact feature order {metadata.get('features')} does not match expected {list(FEATURE_ORDER)}"
            )
        if anomaly_threshold is not None:
            metadata["anomaly"]["threshold"] = float(anomaly_threshold)

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(ort_threads))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        anomaly_session = ort.InferenceSession(
            str(directory / metadata["anomaly"]["onnx_file"]),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        rul_session = ort.InferenceSession(
            str(directory / metadata["rul"]["onnx_file"]),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        anomaly_input = anomaly_session.get_inputs()[0].name
        rul_input = rul_session.get_inputs()[0].name
        anomaly_outputs = [output.name for output in anomaly_session.get_outputs()]
        rul_outputs = [output.name for output in rul_session.get_outputs()]

        probability_output = metadata["anomaly"].get("probability_output")
        if probability_output not in anomaly_outputs:
            raise ValueError(f"Anomaly ONNX outputs {anomaly_outputs} do not include {probability_output!r}")
        rul_output = metadata["rul"].get("output_name")
        if rul_output not in rul_outputs:
            raise ValueError(f"RUL ONNX outputs {rul_outputs} do not include {rul_output!r}")

        return cls(
            metadata=metadata,
            anomaly_session=anomaly_session,
            rul_session=rul_session,
            anomaly_input=anomaly_input,
            anomaly_output=probability_output,
            rul_input=rul_input,
            rul_output=rul_output,
            metadata_path=metadata_path,
        )

    def predict_batch(self, samples: Sequence[TelemetryFeatures]) -> list[RawPrediction]:
        """Run both models on a batch of samples; safe for concurrent calls."""

        if not samples:
            return []
        matrix = np.asarray([sample.as_vector() for sample in samples], dtype=np.float32)

        probabilities = np.asarray(
            self._anomaly_session.run([self._anomaly_output], {self._anomaly_input: matrix})[0],
            dtype=np.float64,
        )
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            scores = probabilities[:, 1]
        else:
            scores = probabilities.reshape(-1)

        rul_values = np.asarray(
            self._rul_session.run([self._rul_output], {self._rul_input: matrix})[0],
            dtype=np.float64,
        ).reshape(-1)
        rul_values = np.clip(rul_values, self.clip_min_hours, self.clip_max_hours)

        return [
            RawPrediction(anomaly_score=float(score), rul_hours=float(rul))
            for score, rul in zip(scores, rul_values, strict=True)
        ]
