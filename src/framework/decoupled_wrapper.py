"""
Decoupled Dynamic Adaptive Framework - Model-Agnostic Adaptive Wrapper
Encapsulates any baseline classifier with Multivariate Window CUSUM detection
and Adaptive Sample Processing (ASP).
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .cusum_detector import MultivariateWindowCUSUM, DriftDetectionResult
from .adaptive_sample_processor import AdaptiveSampleProcessor, ASPConfig


class DecoupledAdaptiveWrapper:
    """
    Decoupled Dynamic Adaptive Wrapper:
    Wraps any base model (DT, SVM, ANN, etc.) with:
    1. Multivariate Window CUSUM severity detector.
    2. Adaptive Sample Processor (historical buffer filtering, minority SMOTE/jitter, dynamic class weighting).
    """

    def __init__(
        self,
        base_model: Any,
        num_classes: int,
        classes: Optional[List[Any]] = None,
        window_size_wh: int = 10,
        omega: float = 4.5,
        delta_0: float = 0.3,
        asp_config: Optional[ASPConfig] = None,
        seed: int = 42,
    ):
        self.base_model = base_model
        self.name = f"{getattr(base_model, 'name', base_model.__class__.__name__)}+ASP"
        self.num_classes = num_classes
        self.classes = classes if classes is not None else getattr(base_model, "classes", None)
        self.window_size_wh = window_size_wh
        self.seed = seed

        # Multivariate CUSUM Detector
        self.detector = MultivariateWindowCUSUM(
            omega=omega,
            delta_0=delta_0,
            window_size_wh=window_size_wh,
        )

        # Adaptive Sample Processor
        self.asp = AdaptiveSampleProcessor(config=asp_config)

        # Historical buffers for W_h chunks
        self.history_X: List[np.ndarray] = []
        self.history_y: List[np.ndarray] = []
        self.chunk_count = 0

    def test_chunk(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Interleaved test step: tests base model on incoming chunk D_t.
        Returns: (preds, racc, hits).
        """
        return self.base_model.test_chunk(X, y)

    def train_chunk(
        self,
        X: np.ndarray,
        y: np.ndarray,
        return_diag: bool = False,
    ) -> Tuple[Any, Optional[Dict[str, Any]]]:
        """
        Interleaved train step with ASP adaptation:
        1. Drift detection via Multivariate Window CUSUM.
        2. If drift confirmed: filter historical buffer & augment training chunk.
        3. Train base model on processed training chunk with dynamic weights.
        4. Update historical buffers and CUSUM reference distribution.
        """
        self.chunk_count += 1
        raw_X = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y)

        # 1. Drift Detection
        t_det_start = time.perf_counter()
        if self.chunk_count > 1 and len(self.detector.history_chunks) > 0:
            det_res = self.detector.detect(raw_X)
        else:
            det_res = DriftDetectionResult(
                drift_detected=False,
                drift_type=None,
                theta=0.0,
                drift_score_max=0.0,
                num_drifted_features=0,
                total_features=raw_X.shape[1],
                drifted_features=[],
                delta=self.detector.current_delta,
                next_delta=self.detector.current_delta,
            )
        detect_latency_ms = (time.perf_counter() - t_det_start) * 1000.0

        # 2. Adaptive Sample Processing
        t_asp_start = time.perf_counter()
        train_X, train_y, sample_weights, num_augmented = self.asp.process(
            current_X=raw_X,
            current_y=arr_y,
            history_X=self.history_X,
            history_y=self.history_y,
            model=getattr(self.base_model, "model", self.base_model),
            drift_type=det_res.drift_type,
            theta=det_res.theta,
            num_classes=self.num_classes,
            classes=self.classes,
            seed=self.seed + self.chunk_count,
        )

        # 3. Train base model on processed chunk
        t_fit_start = time.perf_counter()
        # Pass sample_weights if supported by base model
        try:
            train_output = self.base_model.train_chunk(train_X, train_y, sample_weight=sample_weights)
        except TypeError:
            train_output = self.base_model.train_chunk(train_X, train_y)
        train_latency_ms = (time.perf_counter() - t_fit_start) * 1000.0
        adaptation_latency_ms = (time.perf_counter() - t_asp_start) * 1000.0

        # 4. Update History
        self.detector.update_history(raw_X)
        self.history_X.append(raw_X)
        self.history_y.append(arr_y)
        if len(self.history_X) > self.window_size_wh:
            self.history_X.pop(0)
            self.history_y.pop(0)

        diag = None
        if return_diag:
            diag = {
                "drift_result": det_res,
                "num_augmented": num_augmented,
                "detect_latency_ms": detect_latency_ms,
                "adapt_latency_ms": adaptation_latency_ms,
                "train_latency_ms": train_latency_ms,
                "buffer_memory_mb": self.get_buffer_memory_mb(),
            }

        return train_output, diag

    def get_buffer_memory_mb(self) -> float:
        """Physical RAM footprint of historical buffer Wh in MB."""
        b_x = sum(x.nbytes for x in self.history_X)
        b_y = sum(y.nbytes for y in self.history_y)
        b_cusum = sum(c.nbytes for c in self.detector.history_chunks)
        return float((b_x + b_y + b_cusum) / (1024.0 * 1024.0))

    def get_model_size_mb(self) -> float:
        """Base model memory footprint in MB."""
        if hasattr(self.base_model, "get_model_size_mb"):
            return self.base_model.get_model_size_mb()
        return 0.1

    def reset(self, seed: Optional[int] = None) -> None:
        """Resets both base model and decoupled adaptive components."""
        new_seed = seed or self.seed
        self.detector.reset()
        self.history_X = []
        self.history_y = []
        self.chunk_count = 0
        if hasattr(self.base_model, "reset"):
            self.base_model.reset(new_seed)
