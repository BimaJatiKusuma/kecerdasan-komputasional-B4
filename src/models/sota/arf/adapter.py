"""
SOTA Adapter: Adaptive Random Forest (ARF)
Uses the official `river.forest.ARFClassifier` implementation.

Reference:
    Gomes, H. M., et al. (2017). Adaptive random forests for evolving data stream classification.
    Machine Learning, 106(9-10), 1469-1495.
    Library: https://riverml.xyz/latest/api/forest/ARFClassifier/
"""

from __future__ import annotations
import sys
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
from river import forest

from models.base import StreamModelBase


class ARFModel(StreamModelBase):
    """Thin benchmark adapter around official River ARFClassifier."""

    name = "ARF"

    def __init__(self, seed: int = 42, n_models: int = 10):
        self.seed = seed
        self.n_models = n_models
        self.model = self._build()

    def _build(self) -> forest.ARFClassifier:
        return forest.ARFClassifier(n_models=self.n_models, seed=self.seed)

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

        # Note: River's ARFClassifier.learn_one handles online bagging internally
        # via Poisson(lambda_value=6) and ignores external sample weights.
        for xi, yi in zip(arr_X, arr_y):
            self.model.learn_one(xi, yi)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        raw_bytes = getattr(self.model, "_raw_memory_usage", None)
        if raw_bytes is not None and raw_bytes > 0:
            return float(raw_bytes / (1024.0 * 1024.0))
        return float(sys.getsizeof(self.model) / (1024.0 * 1024.0))
