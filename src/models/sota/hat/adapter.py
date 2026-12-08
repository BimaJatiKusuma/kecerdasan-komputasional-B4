"""
SOTA Adapter: Hoeffding Adaptive Tree (HAT)
Uses the official `river.tree.HoeffdingAdaptiveTreeClassifier` implementation.

Reference:
    Bifet, A., & Gavaldà, R. (2009). Adaptive learning from evolving data streams.
    Advances in Intelligent Data Analysis VIII, LNCS 5772, 249-260.
    Library: https://riverml.xyz/latest/api/tree/HoeffdingAdaptiveTreeClassifier/
"""

from __future__ import annotations
import sys
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
from river import tree

from models.base import StreamModelBase


class HATModel(StreamModelBase):
    """Thin benchmark adapter around official River HoeffdingAdaptiveTreeClassifier."""

    name = "HAT"

    def __init__(self, seed: int = 42, grace_period: int = 100, delta: float = 1e-4):
        self.seed = seed
        self.grace_period = grace_period
        self.delta = delta
        self.model = self._build()

    def _build(self) -> tree.HoeffdingAdaptiveTreeClassifier:
        return tree.HoeffdingAdaptiveTreeClassifier(
            seed=self.seed,
            grace_period=self.grace_period,
            delta=self.delta,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = (
            X.to_dict("records")
            if isinstance(X, pd.DataFrame)
            else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        )
        arr_y = np.asarray(y)

        preds = []
        hits = 0
        for xi, yi in zip(arr_X, arr_y):
            p = self.model.predict_one(xi)
            preds.append(p)
            hits += int(p is not None and str(p) == str(yi))

        preds_arr = np.array(preds, dtype=object)
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds_arr, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_X = (
            X.to_dict("records")
            if isinstance(X, pd.DataFrame)
            else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        )
        arr_y = np.asarray(y)
        weights = sample_weight if sample_weight is not None else [1.0] * len(arr_y)

        for xi, yi, w in zip(arr_X, arr_y, weights):
            self.model.learn_one(xi, yi, w=float(w))

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        raw_bytes = getattr(self.model, "_raw_memory_usage", None)
        if raw_bytes is not None and raw_bytes > 0:
            return float(raw_bytes / (1024.0 * 1024.0))
        return float(sys.getsizeof(self.model) / (1024.0 * 1024.0))
