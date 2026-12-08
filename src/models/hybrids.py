"""
Decoupled Dynamic Adaptive Benchmark - Proposed Hybrid Models
Integrates Decoupled Adaptive Sample Processing (ASP) and Window CUSUM with:
1. DT+ASP (DecisionTree + ASP)
2. SVM+ASP (OnlineSVM + ASP)
3. ANN+ASP (OnlineANN + ASP)
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from .base import StreamModelBase
from .baselines import DecisionTreeBaseline, OnlineSVMBaseline, OnlineANNBaseline
from framework.decoupled_wrapper import DecoupledAdaptiveWrapper
from framework.adaptive_sample_processor import ASPConfig


class DT_ASP_Model(StreamModelBase):
    """Hybrid Model 1: Decision Tree + Decoupled ASP."""

    name = "DT+ASP"

    def __init__(
        self,
        seed: int = 42,
        num_classes: int = 2,
        classes: Optional[List[Any]] = None,
        window_size_wh: int = 10,
        omega: float = 4.5,
        delta_0: float = 0.3,
        asp_config: Optional[ASPConfig] = None,
    ):
        self.seed = seed
        self.num_classes = num_classes
        self.classes = classes
        self.window_size_wh = window_size_wh
        self.omega = omega
        self.delta_0 = delta_0
        self.asp_config = asp_config
        self.wrapper = self._build()

    def _build(self) -> DecoupledAdaptiveWrapper:
        base = DecisionTreeBaseline(seed=self.seed)
        return DecoupledAdaptiveWrapper(
            base_model=base,
            num_classes=self.num_classes,
            classes=self.classes,
            window_size_wh=self.window_size_wh,
            omega=self.omega,
            delta_0=self.delta_0,
            asp_config=self.asp_config,
            seed=self.seed,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        return self.wrapper.test_chunk(X, y)

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
        return_diag: bool = False,
    ) -> Any:
        return self.wrapper.train_chunk(X, y, return_diag=return_diag)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.wrapper = self._build()

    def get_model_size_mb(self) -> float:
        return self.wrapper.get_model_size_mb()

    def get_buffer_memory_mb(self) -> float:
        return self.wrapper.get_buffer_memory_mb()


class SVM_ASP_Model(StreamModelBase):
    """Hybrid Model 2: Online SVM + Decoupled ASP."""

    name = "SVM+ASP"

    def __init__(
        self,
        seed: int = 42,
        num_classes: int = 2,
        classes: Optional[List[Any]] = None,
        window_size_wh: int = 10,
        omega: float = 4.5,
        delta_0: float = 0.3,
        asp_config: Optional[ASPConfig] = None,
    ):
        self.seed = seed
        self.num_classes = num_classes
        self.classes = classes
        self.window_size_wh = window_size_wh
        self.omega = omega
        self.delta_0 = delta_0
        self.asp_config = asp_config
        self.wrapper = self._build()

    def _build(self) -> DecoupledAdaptiveWrapper:
        base = OnlineSVMBaseline(seed=self.seed, classes=self.classes)
        return DecoupledAdaptiveWrapper(
            base_model=base,
            num_classes=self.num_classes,
            classes=self.classes,
            window_size_wh=self.window_size_wh,
            omega=self.omega,
            delta_0=self.delta_0,
            asp_config=self.asp_config,
            seed=self.seed,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        return self.wrapper.test_chunk(X, y)

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
        return_diag: bool = False,
    ) -> Any:
        return self.wrapper.train_chunk(X, y, return_diag=return_diag)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.wrapper = self._build()

    def get_model_size_mb(self) -> float:
        return self.wrapper.get_model_size_mb()

    def get_buffer_memory_mb(self) -> float:
        return self.wrapper.get_buffer_memory_mb()


class ANN_ASP_Model(StreamModelBase):
    """Hybrid Model 3: Online ANN + Decoupled ASP."""

    name = "ANN+ASP"

    def __init__(
        self,
        seed: int = 42,
        num_classes: int = 2,
        classes: Optional[List[Any]] = None,
        hidden_layer_sizes: Tuple[int, ...] = (32,),
        window_size_wh: int = 10,
        omega: float = 4.5,
        delta_0: float = 0.3,
        asp_config: Optional[ASPConfig] = None,
    ):
        self.seed = seed
        self.num_classes = num_classes
        self.classes = classes
        self.hidden_layer_sizes = hidden_layer_sizes
        self.window_size_wh = window_size_wh
        self.omega = omega
        self.delta_0 = delta_0
        self.asp_config = asp_config
        self.wrapper = self._build()

    def _build(self) -> DecoupledAdaptiveWrapper:
        base = OnlineANNBaseline(
            seed=self.seed,
            hidden_layer_sizes=self.hidden_layer_sizes,
            classes=self.classes,
        )
        return DecoupledAdaptiveWrapper(
            base_model=base,
            num_classes=self.num_classes,
            classes=self.classes,
            window_size_wh=self.window_size_wh,
            omega=self.omega,
            delta_0=self.delta_0,
            asp_config=self.asp_config,
            seed=self.seed,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        return self.wrapper.test_chunk(X, y)

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
        return_diag: bool = False,
    ) -> Any:
        return self.wrapper.train_chunk(X, y, return_diag=return_diag)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.wrapper = self._build()

    def get_model_size_mb(self) -> float:
        return self.wrapper.get_model_size_mb()

    def get_buffer_memory_mb(self) -> float:
        return self.wrapper.get_buffer_memory_mb()
