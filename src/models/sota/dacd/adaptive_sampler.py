"""
Dynamic Adaptive Concept Drift (DACD) - Adaptive Sampler Module
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module implements:
1. Historical sample filtering based on model prediction confidence P(y|x) >= phi (Eq. 21).
2. Training sample augmentation with class priority and sampling ratio rho (Eq. 22 & 23).
"""

from __future__ import annotations
from typing import List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn


def compute_phi(drift_type: str, theta: float) -> float:
    """
    Computes confidence filtering threshold phi according to Eq. 21:
        phi = min(1, 0.6 + 0.1 * theta) if Abrupt
        phi = min(1, 0.7 + 0.2 * theta) if Gradual
    """
    if str(drift_type).lower() == "abrupt":
        return float(np.clip(0.6 + 0.1 * theta, 0.0, 1.0))
    else:
        return float(np.clip(0.7 + 0.2 * theta, 0.0, 1.0))


def filter_historical_samples(
    history_X: List[np.ndarray],
    history_y: List[np.ndarray],
    model: nn.Module,
    phi: float,
    device: str = "cpu",
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filters historical samples from W_h chunks where P(y|x) >= phi.
    Returns (filtered_X, filtered_y).
    """
    if len(history_X) == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X_all = np.vstack(history_X).astype(np.float32)
    y_all = np.concatenate(history_y).astype(np.int64)
    total_samples = len(y_all)

    if total_samples == 0:
        return np.empty((0, X_all.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

    model.eval()
    dev = torch.device(device)
    probs_list = []

    with torch.no_grad():
        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)
            batch_X = torch.from_numpy(X_all[start_idx:end_idx]).to(dev)
            outputs = model(batch_X)

            # Check if binary (output dim 1) or multiclass (output dim > 1)
            if outputs.shape[1] == 1:
                batch_probs = torch.sigmoid(outputs).squeeze(1).cpu().numpy()
                batch_y = y_all[start_idx:end_idx]
                # P(y=1|x) = p, P(y=0|x) = 1 - p
                p_true = np.where(batch_y == 1, batch_probs, 1.0 - batch_probs)
            else:
                batch_probs = torch.softmax(outputs, dim=1).cpu().numpy()
                batch_y = y_all[start_idx:end_idx]
                p_true = batch_probs[np.arange(len(batch_y)), batch_y]

            probs_list.append(p_true)

    all_p_true = np.concatenate(probs_list)
    retained_mask = (all_p_true >= phi)

    filtered_X = X_all[retained_mask]
    filtered_y = y_all[retained_mask]
    return filtered_X, filtered_y


def augment_training_data(
    current_X: np.ndarray,
    current_y: np.ndarray,
    filtered_X: np.ndarray,
    filtered_y: np.ndarray,
    rho: float,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Augments current data chunk D_t with samples drawn from filtered historical set S_t.
    According to Eq. 22 & 23:
        priorities_a = 1.0 - m_a / n
        M_a = floor(m_a * rho * priorities_a)
    
    Returns (augmented_X, augmented_y, num_samples_added).
    """
    n = len(current_y)
    if n == 0 or len(filtered_y) == 0:
        return current_X, current_y, 0

    rng = np.random.default_rng(seed)
    unique_classes = np.unique(current_y)
    selected_X_list = [current_X]
    selected_y_list = [current_y]
    total_added = 0

    for a in unique_classes:
        m_a = int(np.sum(current_y == a))
        priorities_a = 1.0 - (float(m_a) / float(n))
        M_a = int(np.floor(m_a * rho * priorities_a))

        if M_a <= 0:
            continue

        hist_a_indices = np.where(filtered_y == a)[0]
        if len(hist_a_indices) == 0:
            continue

        if len(hist_a_indices) <= M_a:
            chosen = hist_a_indices
        else:
            chosen = rng.choice(hist_a_indices, size=M_a, replace=False)

        selected_X_list.append(filtered_X[chosen])
        selected_y_list.append(filtered_y[chosen])
        total_added += len(chosen)

    augmented_X = np.vstack(selected_X_list)
    augmented_y = np.concatenate(selected_y_list)
    return augmented_X, augmented_y, total_added


def adaptive_sample_processing(
    current_X: np.ndarray,
    current_y: np.ndarray,
    history_X: List[np.ndarray],
    history_y: List[np.ndarray],
    model: nn.Module,
    drift_type: Optional[str],
    theta: float,
    rho_abrupt: float = 0.3,
    rho_gradual: float = 0.6,
    device: str = "cpu",
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Holistic adaptive sample processing pipeline (Algorithm 1, lines 11-15).
    If drift_type is None, returns current chunk without augmentation.
    """
    if drift_type is None or len(history_X) == 0:
        return current_X, current_y, 0

    rho = rho_abrupt if str(drift_type).lower() == "abrupt" else rho_gradual
    phi = compute_phi(drift_type, theta)

    filtered_X, filtered_y = filter_historical_samples(
        history_X=history_X,
        history_y=history_y,
        model=model,
        phi=phi,
        device=device,
    )

    augmented_X, augmented_y, num_added = augment_training_data(
        current_X=current_X,
        current_y=current_y,
        filtered_X=filtered_X,
        filtered_y=filtered_y,
        rho=rho,
        seed=seed,
    )

    return augmented_X, augmented_y, num_added
