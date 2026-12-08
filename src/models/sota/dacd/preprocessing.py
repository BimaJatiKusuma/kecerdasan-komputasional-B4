"""
Dynamic Adaptive Concept Drift (DACD) - Data Preprocessing Module
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module handles:
1. Data standardization per chunk and standardized difference calculation (Eq. 1, 3, 4, 5).
2. Dynamic class weights computation to handle class imbalance (Eq. 2).
3. Label remapping to contiguous integers 0..K-1.
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd


def standardize(
    X: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features according to Eq. 1:
        x_scaled = (x - mu) / sigma
    
    If mean and std are not provided, they are computed from X.
    Returns (X_scaled, mean, std).
    """
    X_arr = np.asarray(X, dtype=np.float32)
    if mean is None:
        mean = np.mean(X_arr, axis=0)
    if std is None:
        std = np.std(X_arr, axis=0)
    
    # Avoid near-zero division on constant features (e.g. sparse one-hot columns)
    safe_std = np.where(std < 1e-4, 1.0, std)
    X_scaled = (X_arr - mean) / safe_std
    return X_scaled, mean, safe_std


def compute_reference_stats(
    X_ref: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes reference distribution statistics (Eq. 3 & Eq. 4):
        mu_ref = (1 / N) * sum(x_i)
        sigma_ref = sqrt((1 / N) * sum((x_i - mu_ref)^2))
    """
    X_arr = np.asarray(X_ref, dtype=np.float32)
    mu_ref = np.mean(X_arr, axis=0)
    sigma_ref = np.std(X_arr, axis=0)
    safe_sigma_ref = np.where(sigma_ref < eps, eps, sigma_ref)
    return mu_ref, safe_sigma_ref


def compute_standardized_difference(
    X_current: np.ndarray,
    mu_ref: np.ndarray,
    sigma_ref: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Computes standardized difference d_{i,j} according to Eq. 5:
        d_{i,j} = (x_{i,j} - mu_{ref, j}) / sigma_{ref, j}
    """
    X_arr = np.asarray(X_current, dtype=np.float32)
    # If feature is constant in reference window (sigma ~ 0), avoid division by near-zero
    # which would falsely produce astronomical drift scores (e.g. 1e8).
    safe_sigma = np.where(sigma_ref < 1e-4, 1.0, sigma_ref)
    return (X_arr - mu_ref) / safe_sigma


def compute_class_weights(
    y: Union[np.ndarray, list, pd.Series],
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """
    Computes dynamic class weights according to Eq. 2:
        w_i = N / (K * n_i)
    where:
        w_i: weight for class i
        n_i: number of samples in class i
        N: total number of samples
        K: total number of classes
    
    Returns an array of shape (K,) with class weights.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    N = len(y_arr)
    if N == 0:
        return np.ones(num_classes or 1, dtype=np.float32)

    unique_classes, counts = np.unique(y_arr, return_counts=True)
    count_dict = dict(zip(unique_classes, counts))

    if num_classes is None:
        K = max(len(unique_classes), int(np.max(y_arr)) + 1)
    else:
        K = num_classes

    weights = np.ones(K, dtype=np.float32)
    for c in range(K):
        n_c = count_dict.get(c, 0)
        if n_c > 0:
            weights[c] = float(N) / float(K * n_c)
        else:
            weights[c] = 1.0  # Safe default for absent classes

    return weights


class LabelRemapper:
    """
    Maps arbitrary classes to contiguous integer indices 0..K-1.
    Maintains learned mappings across streaming chunks.
    """

    def __init__(self):
        self.label_to_idx: Dict[Union[int, str], int] = {}
        self.idx_to_label: Dict[int, Union[int, str]] = {}
        self.num_classes = 0

    def fit_partial(self, y: Union[np.ndarray, list, pd.Series]) -> None:
        """Register any newly seen classes."""
        for label in y:
            # Handle float/int/str clean representation
            lbl_key = int(label) if isinstance(label, (int, np.integer)) or (isinstance(label, float) and label.is_integer()) else str(label)
            if lbl_key not in self.label_to_idx:
                idx = self.num_classes
                self.label_to_idx[lbl_key] = idx
                self.idx_to_label[idx] = lbl_key
                self.num_classes += 1

    def transform(self, y: Union[np.ndarray, list, pd.Series]) -> np.ndarray:
        """Transforms labels to integer indices."""
        self.fit_partial(y)
        res = []
        for label in y:
            lbl_key = int(label) if isinstance(label, (int, np.integer)) or (isinstance(label, float) and label.is_integer()) else str(label)
            res.append(self.label_to_idx[lbl_key])
        return np.array(res, dtype=np.int64)

    def inverse_transform(self, y_idx: Union[np.ndarray, list]) -> list:
        """Inverse transforms integer indices to original labels."""
        return [self.idx_to_label[int(idx)] for idx in y_idx]
