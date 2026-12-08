"""
SOTA Adapter: Dynamic Adaptive Concept Drift (DACD)
Wraps the standalone monolithic PyTorch DACD reference implementation (Qi et al., 2026)
contained in this submodule (`model_nn.py`, `adaptive_sampler.py`, `cusum_detector.py`, `preprocessing.py`).

Reference:
    Qi, H., Liu, C., Qi, X., Shi, Y., & Jiang, G. (2026). DACD: a dynamic adaptive
    concept drift learning method for streaming data. Applied Intelligence, 56:483.
    DOI: https://doi.org/10.1007/s10489-026-07520-7
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch

from models.base import StreamModelBase
from .cusum_detector import MultivariateWindowCUSUM
from .model_nn import DACDModelWrapper
from .adaptive_sampler import adaptive_sample_processing
from .preprocessing import standardize


class DACDModel(StreamModelBase):
    """Monolithic PyTorch DACD Baseline (Qi et al., 2026)."""

    name = "DACD"

    def __init__(
        self,
        seed: int = 42,
        classes: Optional[List[Any]] = None,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        use_embedding: Optional[bool] = None,
        filter_epochs: int = 10,
        device: Optional[str] = None,
    ):
        self.seed = int(seed)
        self.classes = list(classes) if classes is not None else None
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.use_embedding_config = use_embedding
        self.active_use_embedding: bool = bool(use_embedding) if use_embedding is not None else False
        self.filter_epochs = int(filter_epochs)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.history_X: List[np.ndarray] = []
        self.history_y: List[np.ndarray] = []
        self.cusum = MultivariateWindowCUSUM(omega=4.5, delta_0=0.3)
        self.wrapper: Optional[DACDModelWrapper] = None
        self.class_to_idx: Dict[Any, int] = {}
        self.idx_to_class: Dict[int, Any] = {}
        self.fitted = False
        self._chunk_count = 0

        if self.classes is not None:
            self._init_label_map(self.classes)

    def _init_label_map(self, classes: List[Any]) -> None:
        self.class_to_idx = {}
        self.idx_to_class = {}
        for idx, c in enumerate(classes):
            self.class_to_idx[c] = idx
            self.idx_to_class[idx] = c

    @staticmethod
    def _detect_binary_features(X: np.ndarray) -> bool:
        """
        Auto-detects high-dimensional binary-featured streams (e.g., LED_abrupt,
        LED_gradual, Covertype) per Qi et al. (2026) Section 3.3.1.
        """
        D = X.shape[1]
        if D < 10:
            return False
        binary_cols = 0
        for j in range(D):
            u = np.unique(X[:, j])
            if len(u) <= 2 and set(u.tolist()).issubset({0.0, 1.0}):
                binary_cols += 1
        return (binary_cols / float(D)) >= 0.5

    def _init_wrapper(self, input_dim: int, num_classes: int, use_embedding: bool) -> None:
        self.active_use_embedding = use_embedding
        self.wrapper = DACDModelWrapper(
            input_dim=input_dim,
            num_classes=num_classes,
            use_embedding=use_embedding,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            epochs=self.epochs,
            device=self.device,
            seed=self.seed,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y)

        if not self.fitted or self.wrapper is None:
            fallback = self.classes[0] if self.classes is not None else None
            preds = np.full(len(arr_y), fallback, dtype=object)
            if fallback is None:
                hits = 0
            else:
                hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
            racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
            return preds, racc, hits

        Xs, _, _ = standardize(arr_X)
        preds_idx = self.wrapper.predict(Xs)
        preds = np.array([self.idx_to_class.get(int(idx), None) for idx in preds_idx], dtype=object)

        # Strict exact comparison against true labels (unseen labels are never mapped to class 0)
        hits = int(np.sum((preds != None) & (preds.astype(str) == arr_y.astype(str))))  # noqa: E711
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        self._chunk_count += 1
        arr_X = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y)

        for c in arr_y:
            if c not in self.class_to_idx:
                idx = len(self.class_to_idx)
                self.class_to_idx[c] = idx
                self.idx_to_class[idx] = c

        num_classes = max(len(self.class_to_idx), len(self.classes) if self.classes else 2)
        if self.wrapper is None:
            use_emb = (
                bool(self.use_embedding_config)
                if self.use_embedding_config is not None
                else self._detect_binary_features(arr_X)
            )
            self._init_wrapper(
                input_dim=arr_X.shape[1],
                num_classes=num_classes,
                use_embedding=use_emb,
            )

        Xs, _, _ = standardize(arr_X)
        y_enc = np.array([self.class_to_idx[c] for c in arr_y], dtype=np.int64)

        det_res = self.cusum.detect(arr_X)
        self.cusum.update_history(arr_X)

        if det_res.drift_detected and len(self.history_X) > 0:
            # Build low-confidence sample filter F aligned with current chunk D'_t
            # (Qi et al., 2026 Section 3.4.1 & Fig. 4)
            filter_model = (
                self.wrapper.build_current_filter(Xs, y_enc, filter_epochs=self.filter_epochs)
                if self.filter_epochs > 0
                else self.wrapper.net
            )
            D_train_X, D_train_y, _ = adaptive_sample_processing(
                current_X=Xs,
                current_y=y_enc,
                history_X=self.history_X,
                history_y=self.history_y,
                model=filter_model,
                drift_type=det_res.drift_type,
                theta=det_res.theta,
                device=self.device,
                seed=self.seed + self._chunk_count,
            )
        else:
            D_train_X, D_train_y = Xs, y_enc

        self.wrapper.train_chunk(D_train_X, D_train_y)
        self.fitted = True

        self.history_X.append(Xs)
        self.history_y.append(y_enc)
        if len(self.history_X) > 10:
            self.history_X.pop(0)
            self.history_y.pop(0)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.history_X = []
        self.history_y = []
        self.cusum.reset()
        self.wrapper = None
        self.fitted = False
        self._chunk_count = 0
        self.active_use_embedding = bool(self.use_embedding_config) if self.use_embedding_config is not None else False
        if self.classes is not None:
            self._init_label_map(self.classes)
        else:
            self.class_to_idx = {}
            self.idx_to_class = {}

    def get_model_size_mb(self) -> float:
        if self.wrapper is not None:
            return self.wrapper.get_model_size_mb()
        return 0.1
