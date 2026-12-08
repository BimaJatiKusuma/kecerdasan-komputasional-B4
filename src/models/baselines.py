"""
Decoupled Dynamic Adaptive Benchmark - Baseline Models
Implements pure streaming baselines:
1. DecisionTree (Hoeffding Tree via River)
2. OnlineSVM (Linear SGD Hinge Loss via scikit-learn)
3. OnlineANN (Online MLP via scikit-learn / PyTorch)
"""

from __future__ import annotations
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from river import tree
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier

from .base import StreamModelBase, OnlineScaler


class DecisionTreeBaseline(StreamModelBase):
    """
    Pure Decision Tree baseline: Hoeffding Tree (River).
    Stream-native tree learning without drift adaptation.
    """

    name = "DT"

    def __init__(self, seed: int = 42, grace_period: int = 100, delta: float = 1e-4):
        self.seed = seed
        self.grace_period = grace_period
        self.delta = delta
        self.model = self._build()

    def _build(self) -> tree.HoeffdingTreeClassifier:
        return tree.HoeffdingTreeClassifier(grace_period=self.grace_period, delta=self.delta)

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)

        preds = []
        hits = 0
        for xi, yi in zip(arr_X, arr_y):
            p = self.model.predict_one(xi)
            preds.append(p if p is not None else arr_y[0])
            hits += int(preds[-1] == yi)

        preds_arr = np.array(preds)
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds_arr, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)
        weights = sample_weight if sample_weight is not None else [1.0] * len(arr_y)

        for xi, yi, w in zip(arr_X, arr_y, weights):
            self.model.learn_one(xi, yi, w=float(w))

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        # River model rough in-memory size
        return float(sys.getsizeof(self.model) / (1024.0 * 1024.0)) + 0.05


class OnlineSVMBaseline(StreamModelBase):
    """
    Pure Online SVM baseline: Linear SGD with Hinge Loss.
    Updated per-chunk via partial_fit with strictly online scaling.
    """

    name = "SVM"

    def __init__(self, seed: int = 42, alpha: float = 1e-4, classes: Optional[List[Any]] = None):
        self.seed = seed
        self.alpha = alpha
        self.classes = classes
        self.scaler = OnlineScaler()
        self.model = self._build()

    def _build(self) -> SGDClassifier:
        return SGDClassifier(loss="hinge", alpha=self.alpha, random_state=self.seed)

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_y = np.asarray(y)
        Xs = self.scaler.transform(X)

        try:
            preds = self.model.predict(Xs)
        except Exception:
            # Model not yet fitted (e.g. prior to warm-up)
            fallback = self.classes[0] if self.classes is not None else arr_y[0]
            preds = np.full(len(arr_y), fallback)

        hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_y = np.asarray(y)
        Xs = self.scaler.transform(X)
        self.scaler.update(X)

        if self.classes is None:
            self.classes = sorted(np.unique(arr_y).tolist())

        try:
            self.model.partial_fit(Xs, arr_y, classes=self.classes, sample_weight=sample_weight)
        except Exception:
            self.model.partial_fit(Xs, arr_y, classes=self.classes)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.scaler.reset()
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        coef_bytes = (self.model.coef_.nbytes + self.model.intercept_.nbytes) if hasattr(self.model, "coef_") else 1024
        return float(coef_bytes / (1024.0 * 1024.0))


class OnlineANNBaseline(StreamModelBase):
    """
    Pure Online ANN baseline: Multi-Layer Perceptron (MLP) Classifier.
    Mini-batch online incremental learning via partial_fit with strictly online scaling.
    """

    name = "ANN"

    def __init__(
        self,
        seed: int = 42,
        hidden_layer_sizes: Tuple[int, ...] = (32,),
        classes: Optional[List[Any]] = None,
    ):
        self.seed = seed
        self.hidden_layer_sizes = hidden_layer_sizes
        self.classes = classes
        self.scaler = OnlineScaler()
        self.model = self._build()

    def _build(self) -> MLPClassifier:
        return MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            random_state=self.seed,
            max_iter=1,
            warm_start=False,
            solver="adam",
            learning_rate_init=0.005,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_y = np.asarray(y)
        Xs = self.scaler.transform(X)

        try:
            preds = self.model.predict(Xs)
        except Exception:
            fallback = self.classes[0] if self.classes is not None else arr_y[0]
            preds = np.full(len(arr_y), fallback)

        hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_y = np.asarray(y)
        Xs = self.scaler.transform(X)
        self.scaler.update(X)

        if self.classes is None:
            self.classes = sorted(np.unique(arr_y).tolist())

        try:
            self.model.partial_fit(Xs, arr_y, classes=self.classes)
        except Exception:
            # Rebuild if architecture changed
            self.model = self._build()
            self.model.partial_fit(Xs, arr_y, classes=self.classes)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.scaler.reset()
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        total_bytes = 0
        if hasattr(self.model, "coefs_"):
            for w in self.model.coefs_:
                total_bytes += w.nbytes
            for b in self.model.intercepts_:
                total_bytes += b.nbytes
        return float(max(total_bytes, 1024) / (1024.0 * 1024.0))
