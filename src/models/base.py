"""
Decoupled Dynamic Adaptive Benchmark - Base Model Interface
Defines uniform contract for all stream classifiers: Baselines, Hybrids, and SOTA.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


class StreamModelBase(ABC):
    """
    Abstract Base Class for all streaming models in the benchmark.
    """

    name: str = "BaseModel"

    @abstractmethod
    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        """
        Prequential interleaved test step.
        Evaluates model on current incoming data chunk D_t.
        Returns:
            preds: Array of predicted class labels.
            racc: Real-time accuracy on this chunk in range [0, 1].
            hits: Count of correctly predicted samples.
        """
        pass

    @abstractmethod
    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> Any:
        """
        Incremental training step on data chunk D_t.
        """
        pass

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> None:
        """
        Resets model state for fresh initialization or multi-run seed variation.
        """
        pass

    def get_model_size_mb(self) -> float:
        """
        Estimates model memory allocation in Megabytes (MB).
        Default fallback estimates base object footprint.
        """
        return 0.1


class OnlineScaler:
    """
    Strictly Online Incremental Feature Scaler (Welford's Algorithm).
    Standardizes features using ONLY historically observed data to prevent future-data leakage.
    """

    def __init__(self, eps: float = 1e-9):
        self.n = 0
        self.mean: Optional[np.ndarray] = None
        self.m2: Optional[np.ndarray] = None
        self.eps = eps

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if self.mean is None or self.n < 2:
            return arr
        variance = self.m2 / max(self.n - 1, 1)
        scale = np.sqrt(variance + self.eps)
        return (arr - self.mean) / scale

    def update(self, X: Union[np.ndarray, pd.DataFrame]) -> None:
        arr = np.asarray(X, dtype=np.float32)
        if self.mean is None:
            self.mean = np.zeros(arr.shape[1], dtype=np.float32)
            self.m2 = np.zeros(arr.shape[1], dtype=np.float32)
        for row in arr:
            self.n += 1
            delta = row - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (row - self.mean)

    def fit_transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        res = self.transform(X)
        self.update(X)
        return res

    def reset(self) -> None:
        self.n = 0
        self.mean = None
        self.m2 = None
