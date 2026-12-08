"""
Decoupled Dynamic Adaptive Framework - Adaptive Sample Processor (ASP)
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module provides a model-agnostic implementation of the 3 core ASP components:
1. Historical Buffer Filtering:
   Retains historical samples where model confidence P(y|x) >= phi (Eq. 21).
   phi = min(1, 0.6 + 0.1 * theta) if Abrupt
   phi = min(1, 0.7 + 0.2 * theta) if Gradual

2. Minority Class Augmentation:
   Computes class priority priorities_a = 1.0 - m_a / n and allocation M_a = floor(m_a * rho * priorities_a) (Eq. 22, 23).
   Samples from filtered historical buffer S_t; if insufficient, applies continuous SMOTE/jitter synthesis.

3. Dynamic Class Weighting:
   Generates instance-level weights balancing class distribution and drift severity:
   w_a = (1.0 - m_a / n) * (1.0 + 0.5 * theta), normalized to unit mean.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class ASPConfig:
    rho_abrupt: float = 0.3
    rho_gradual: float = 0.6
    jitter_std: float = 0.02
    enable_smote_jitter: bool = True
    enable_dynamic_weighting: bool = True


def compute_phi(drift_type: Optional[str], theta: float) -> float:
    """
    Confidence filtering threshold phi (Eq. 21).
    Abrupt drift allows slightly lower initial threshold (0.6) with faster ramp-up.
    Gradual drift requires stricter confidence threshold (0.7).
    """
    if str(drift_type).lower() == "abrupt":
        return float(np.clip(0.6 + 0.1 * theta, 0.0, 1.0))
    return float(np.clip(0.7 + 0.2 * theta, 0.0, 1.0))


def extract_prediction_probabilities(
    model: Any,
    X: np.ndarray,
    num_classes: int,
    classes: Optional[List[Any]] = None,
) -> np.ndarray:
    """
    Model-agnostic helper to obtain class probability matrix of shape (N, C).
    Supports sklearn models, River models, PyTorch modules, or heuristic margin calibration.
    """
    N = len(X)
    if N == 0:
        return np.zeros((0, num_classes), dtype=np.float32)

    # 1. Check for standard predict_proba method
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)
            probs = np.asarray(probs, dtype=np.float32)
            if classes is not None and hasattr(model, "classes_") and model.classes_ is not None:
                m_classes = [str(c) for c in model.classes_]
                ordered_probs = np.full((N, len(classes)), 1e-6, dtype=np.float32)
                for new_idx, c in enumerate(classes):
                    sc = str(c)
                    if sc in m_classes:
                        old_idx = m_classes.index(sc)
                        if old_idx < probs.shape[1]:
                            ordered_probs[:, new_idx] = probs[:, old_idx]
                s = np.sum(ordered_probs, axis=1, keepdims=True)
                s = np.where(s == 0, 1.0, s)
                return ordered_probs / s
            elif probs.shape == (N, num_classes):
                return probs
            elif probs.shape[1] < num_classes:
                # Pad missing classes with epsilon
                padded = np.full((N, num_classes), 1e-6, dtype=np.float32)
                padded[:, :probs.shape[1]] = probs
                return padded / np.sum(padded, axis=1, keepdims=True)
            return probs
        except Exception:
            pass

    # 2. Check for decision_function (e.g. Linear SVM SGD)
    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X)
            scores = np.asarray(scores, dtype=np.float32)
            if scores.ndim == 1:
                # Binary classification margin -> Sigmoid
                p1 = 1.0 / (1.0 + np.exp(-np.clip(scores, -15.0, 15.0)))
                p0 = 1.0 - p1
                raw_probs = np.column_stack([p0, p1])
            else:
                # Multiclass margin -> Softmax
                exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                raw_probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)

            if classes is not None and hasattr(model, "classes_") and model.classes_ is not None:
                m_classes = [str(c) for c in model.classes_]
                ordered_probs = np.full((N, len(classes)), 1e-6, dtype=np.float32)
                for new_idx, c in enumerate(classes):
                    sc = str(c)
                    if sc in m_classes:
                        old_idx = m_classes.index(sc)
                        if old_idx < raw_probs.shape[1]:
                            ordered_probs[:, new_idx] = raw_probs[:, old_idx]
                s = np.sum(ordered_probs, axis=1, keepdims=True)
                s = np.where(s == 0, 1.0, s)
                return ordered_probs / s
            return raw_probs
        except Exception:
            pass

    # 3. Check for River predict_proba_one
    if hasattr(model, "predict_proba_one"):
        try:
            target_classes = classes if classes is not None else list(range(num_classes))
            probs_list = []
            for row in X:
                # If row is numpy, convert to dict
                x_dict = {f"f{i}": float(v) for i, v in enumerate(row)} if isinstance(row, np.ndarray) else row
                p_dict = model.predict_proba_one(x_dict)
                row_probs = [float(p_dict.get(c, p_dict.get(str(c), 0.0))) for c in target_classes]
                s = sum(row_probs)
                if s > 0:
                    probs_list.append([p / s for p in row_probs])
                else:
                    probs_list.append([1.0 / len(target_classes)] * len(target_classes))
            return np.asarray(probs_list, dtype=np.float32)
        except Exception:
            pass

    # 4. Fallback: uniform distribution if no probability can be extracted
    return np.full((N, num_classes), 1.0 / float(max(1, num_classes)), dtype=np.float32)


class AdaptiveSampleProcessor:
    """
    Model-Agnostic Adaptive Sample Processor for Streaming Concept Drift Adaptation.
    """

    def __init__(self, config: Optional[ASPConfig] = None):
        self.config = config or ASPConfig()

    def filter_historical_samples(
        self,
        history_X: List[np.ndarray],
        history_y: List[np.ndarray],
        model: Any,
        phi: float,
        num_classes: int,
        classes: Optional[List[Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filters historical samples across W_h chunks where P(y|x) >= phi (Eq. 21).
        """
        if len(history_X) == 0:
            return np.empty((0, 0), dtype=np.float32), np.array([], dtype=object)

        X_all = np.vstack(history_X).astype(np.float32)
        y_all = np.concatenate(history_y)
        N = len(y_all)

        if N == 0:
            return np.empty((0, X_all.shape[1]), dtype=np.float32), np.empty((0,), dtype=y_all.dtype)

        # Resolve target classes list
        if classes is not None:
            class_list = list(classes)
        elif hasattr(model, "classes_") and model.classes_ is not None:
            class_list = list(model.classes_)
        else:
            class_list = sorted(list(set(y_all)))

        num_classes = max(num_classes, len(class_list))
        probs = extract_prediction_probabilities(model, X_all, num_classes=num_classes, classes=class_list)

        class_to_idx = {str(c): i for i, c in enumerate(class_list)}
        p_true = np.zeros(N, dtype=np.float32)

        for i, y_val in enumerate(y_all):
            k = class_to_idx.get(str(y_val), None)
            if k is not None and k < probs.shape[1]:
                p_true[i] = probs[i, k]
            else:
                p_true[i] = 1.0 / float(num_classes)

        retained_mask = p_true >= phi
        filtered_X = X_all[retained_mask]
        filtered_y = y_all[retained_mask]

        return filtered_X, filtered_y

    def augment_training_data(
        self,
        current_X: np.ndarray,
        current_y: np.ndarray,
        filtered_X: np.ndarray,
        filtered_y: np.ndarray,
        rho: float,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Augments current chunk D_t with historical samples according to Eq. 22 & Eq. 23.
        If historical buffer contains insufficient samples for a minority class,
        synthesizes samples via feature jitter / continuous SMOTE interpolation.
        """
        n = len(current_y)
        if n == 0:
            return current_X, current_y, 0

        rng = np.random.default_rng(seed)
        unique_classes = np.unique(current_y)
        selected_X_list = [current_X]
        selected_y_list = [current_y]
        total_added = 0

        feat_std = np.std(current_X, axis=0)
        feat_std = np.where(feat_std < 1e-4, 0.05, feat_std)

        for a in unique_classes:
            m_a = int(np.sum(current_y == a))
            priorities_a = 1.0 - (float(m_a) / float(n))
            M_a = int(np.floor(m_a * rho * priorities_a))

            if M_a <= 0:
                continue

            hist_a_indices = np.where(filtered_y == a)[0] if len(filtered_y) > 0 else np.array([], dtype=int)
            available_hist = len(hist_a_indices)

            # Draw available historical samples first
            if available_hist > 0:
                chosen_count = min(available_hist, M_a)
                chosen = rng.choice(hist_a_indices, size=chosen_count, replace=False)
                selected_X_list.append(filtered_X[chosen])
                selected_y_list.append(filtered_y[chosen])
                total_added += chosen_count
                remaining_needed = M_a - chosen_count
            else:
                remaining_needed = M_a

            # If more samples needed and SMOTE/jitter enabled, synthesize minority samples
            if remaining_needed > 0 and self.config.enable_smote_jitter:
                curr_a_indices = np.where(current_y == a)[0]
                if len(curr_a_indices) >= 2:
                    # SMOTE-style pair interpolation: x_syn = x_i + lambda * (x_j - x_i)
                    idx_i = rng.choice(curr_a_indices, size=remaining_needed, replace=True)
                    idx_j = rng.choice(curr_a_indices, size=remaining_needed, replace=True)
                    lambdas = rng.uniform(0.0, 1.0, size=(remaining_needed, 1)).astype(np.float32)
                    syn_X = current_X[idx_i] + lambdas * (current_X[idx_j] - current_X[idx_i])
                    # Add mild jitter
                    noise = rng.normal(0, self.config.jitter_std, size=syn_X.shape) * feat_std
                    syn_X = (syn_X + noise).astype(np.float32)
                elif len(curr_a_indices) == 1:
                    # Single sample jitter
                    base_x = current_X[curr_a_indices[0]]
                    noise = rng.normal(0, self.config.jitter_std, size=(remaining_needed, len(base_x))) * feat_std
                    syn_X = (base_x + noise).astype(np.float32)
                else:
                    syn_X = np.empty((0, current_X.shape[1]), dtype=np.float32)

                if len(syn_X) > 0:
                    syn_y = np.full(len(syn_X), a, dtype=current_y.dtype)
                    selected_X_list.append(syn_X)
                    selected_y_list.append(syn_y)
                    total_added += len(syn_X)

        augmented_X = np.vstack(selected_X_list).astype(np.float32)
        augmented_y = np.concatenate(selected_y_list)
        return augmented_X, augmented_y, total_added

    def compute_dynamic_class_weights(
        self,
        y: np.ndarray,
        theta: float,
        drift_detected: bool,
    ) -> np.ndarray:
        """
        Computes dynamic instance weights w_i based on class distribution and drift severity:
        w_a = (1.0 - m_a / n) * (1.0 + 0.5 * theta)
        Normalized so that mean(w_i) = 1.0.
        """
        N = len(y)
        if N == 0 or not self.config.enable_dynamic_weighting:
            return np.ones(N, dtype=np.float32)

        unique_classes, counts = np.unique(y, return_counts=True)
        class_weight_map = {}

        severity_multiplier = (1.0 + 0.5 * theta) if drift_detected else 1.0

        for cls, count in zip(unique_classes, counts):
            p_a = float(count) / float(N)
            w_a = (1.0 - p_a) * severity_multiplier + 0.1
            class_weight_map[cls] = w_a

        weights = np.array([class_weight_map[c] for c in y], dtype=np.float32)
        mean_w = np.mean(weights)
        if mean_w > 0:
            weights = weights / mean_w
        return weights

    def process(
        self,
        current_X: np.ndarray,
        current_y: np.ndarray,
        history_X: List[np.ndarray],
        history_y: List[np.ndarray],
        model: Any,
        drift_type: Optional[str],
        theta: float,
        num_classes: int,
        classes: Optional[List[Any]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Full ASP pipeline:
        1. If drift detected, computes phi and filters historical buffer.
        2. Augments training chunk using prioritized historical samples + SMOTE/jitter.
        3. Computes dynamic class weights.
        Returns: (train_X, train_y, sample_weights, num_augmented).
        """
        drift_detected = drift_type is not None

        if not drift_detected or len(history_X) == 0:
            weights = self.compute_dynamic_class_weights(current_y, theta=0.0, drift_detected=False)
            return current_X, current_y, weights, 0

        # Step 1: Calculate confidence threshold phi and filter historical buffer
        phi = compute_phi(drift_type, theta)
        filtered_X, filtered_y = self.filter_historical_samples(
            history_X=history_X,
            history_y=history_y,
            model=model,
            phi=phi,
            num_classes=num_classes,
            classes=classes,
        )

        # Step 2: Sample augmentation with ratio rho
        rho = self.config.rho_abrupt if str(drift_type).lower() == "abrupt" else self.config.rho_gradual
        aug_X, aug_y, num_added = self.augment_training_data(
            current_X=current_X,
            current_y=current_y,
            filtered_X=filtered_X,
            filtered_y=filtered_y,
            rho=rho,
            seed=seed,
        )

        # Step 3: Compute dynamic weights
        weights = self.compute_dynamic_class_weights(aug_y, theta=theta, drift_detected=True)

        return aug_X, aug_y, weights, num_added
