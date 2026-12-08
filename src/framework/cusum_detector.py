"""
Decoupled Dynamic Adaptive Framework - Multivariate Window-based CUSUM Detector
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module provides a model-agnostic implementation of:
1. Reference distribution tracking across a window of W_h historical chunks (Eq. 3, 4).
2. Multivariate Two-sided Cumulative Sum (CUSUM) computation per chunk (Eq. 6).
3. Drift score per feature s_j (Eq. 8).
4. Chunk-level drift confirmation: |J_d| >= (1/3) * D with threshold omega = 4.5.
5. Severity coefficient theta (Eq. 9) and dual alarm levels (warning >= 1.5, severe >= 3.0).
6. Drift range L = x_e - x_s + 1 and classification ('Abrupt' vs 'Gradual').
7. Adaptive drift boundary delta update (Eq. 7).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class DriftDetectionResult:
    drift_detected: bool
    drift_type: Optional[str]  # 'Abrupt', 'Gradual', or None
    theta: float  # Severity score (Eq. 9)
    drift_score_max: float
    num_drifted_features: int
    total_features: int
    drifted_features: List[int] = field(default_factory=list)
    drift_start: Optional[int] = None
    drift_end: Optional[int] = None
    drift_range_L: int = 0
    delta: float = 0.3  # boundary used for current chunk
    next_delta: float = 0.3  # boundary for subsequent chunk
    is_warning: bool = False  # theta >= 1.5
    is_severe: bool = False  # theta >= 3.0


class MultivariateWindowCUSUM:
    """
    Model-Agnostic Multivariate Window-based CUSUM Detector.
    Tracks feature distribution shifts over a sliding window of historical chunks.
    """

    def __init__(
        self,
        omega: float = 4.5,
        delta_0: float = 0.3,
        window_size_wh: int = 10,
        chunk_size_s: int = 500,
        theta_severe_cutoff: float = 3.0,
        theta_warning_cutoff: float = 1.5,
        eps: float = 1e-8,
    ):
        self.omega = float(omega)
        self.delta_0 = float(delta_0)
        self.current_delta = float(delta_0)
        self.window_size_wh = int(window_size_wh)
        self.chunk_size_s = int(chunk_size_s)
        self.theta_severe_cutoff = float(theta_severe_cutoff)
        self.theta_warning_cutoff = float(theta_warning_cutoff)
        self.eps = float(eps)

        # Historical raw feature buffer
        self.history_chunks: List[np.ndarray] = []

    def update_history(self, chunk_X: np.ndarray) -> None:
        """Appends completed raw chunk to historical buffer W_hist."""
        arr = np.asarray(chunk_X, dtype=np.float32)
        self.history_chunks.append(arr)
        if len(self.history_chunks) > self.window_size_wh:
            self.history_chunks.pop(0)

    def detect(self, chunk_X: np.ndarray) -> DriftDetectionResult:
        """
        Executes multivariate CUSUM drift detection on current chunk D_t
        against reference distribution W_hist.
        """
        X_curr = np.asarray(chunk_X, dtype=np.float32)
        S, D = X_curr.shape

        if len(self.history_chunks) == 0:
            return DriftDetectionResult(
                drift_detected=False,
                drift_type=None,
                theta=0.0,
                drift_score_max=0.0,
                num_drifted_features=0,
                total_features=D,
                drifted_features=[],
                drift_start=None,
                drift_end=None,
                drift_range_L=0,
                delta=self.current_delta,
                next_delta=self.current_delta,
                is_warning=False,
                is_severe=False,
            )

        # 1. Reference distribution statistics (Eq. 3 & Eq. 4)
        X_ref = np.vstack(self.history_chunks)
        mu_ref = np.mean(X_ref, axis=0)
        sigma_ref = np.std(X_ref, axis=0)
        # Avoid zero or near-zero standard deviation division
        safe_sigma_ref = np.where(sigma_ref < 1e-4, 1.0, sigma_ref)

        # 2. Standardized difference d_{i,j} (Eq. 5)
        d = (X_curr - mu_ref) / safe_sigma_ref

        # 3. Two-sided accumulative CUSUM (Eq. 6)
        CU_pos = np.zeros((S, D), dtype=np.float32)
        CU_neg = np.zeros((S, D), dtype=np.float32)
        delta = self.current_delta

        for i in range(S):
            if i == 0:
                CU_pos[0] = np.maximum(0.0, d[0] - delta)
                CU_neg[0] = np.minimum(0.0, d[0] + delta)
            else:
                CU_pos[i] = np.maximum(0.0, CU_pos[i - 1] + d[i] - delta)
                CU_neg[i] = np.minimum(0.0, CU_neg[i - 1] + d[i] + delta)

        # 4. Drift score per feature s_j (Eq. 8)
        max_pos = np.max(np.abs(CU_pos), axis=0)
        max_neg = np.max(np.abs(CU_neg), axis=0)
        s_j = np.maximum(max_pos, max_neg)

        # 5. Drift confirmation condition: |J_d| >= D / 3 with s_j > omega
        drifted_features = [int(j) for j in range(D) if s_j[j] > self.omega]
        num_drifted = len(drifted_features)
        drift_confirmed = num_drifted >= (D / 3.0)

        s_max = float(np.max(s_j)) if D > 0 else 0.0

        if not drift_confirmed:
            theta = 0.0
            drift_type = None
            next_delta = self.current_delta
            drift_start = None
            drift_end = None
            drift_range_L = 0
            is_warning = False
            is_severe = False
        else:
            # 6. Drift severity coefficient (Eq. 9)
            norm_factor = min(self.omega, 6.0)
            theta = float(s_max / norm_factor)
            is_warning = theta >= self.theta_warning_cutoff
            is_severe = theta >= self.theta_severe_cutoff

            # 7. Drift range L = x_e - x_s + 1
            sig_features = [j for j in drifted_features if s_j[j] >= max(self.omega, 0.1 * s_max)]
            crossings = []
            for j in sig_features:
                cross_pos = np.where(np.abs(CU_pos[:, j]) > self.omega)[0]
                cross_neg = np.where(np.abs(CU_neg[:, j]) > self.omega)[0]
                cross_all = np.concatenate([cross_pos, cross_neg])
                if len(cross_all) > 0:
                    crossings.append(int(np.min(cross_all)))

            if len(crossings) > 0:
                x_s = min(crossings)
                x_e = max(crossings)
                drift_range_L = max(1, x_e - x_s + 1)
            else:
                x_s = 0
                x_e = S - 1
                drift_range_L = S

            drift_start = int(x_s)
            drift_end = int(x_e)

            # Classification: theta >= theta_severe_cutoff and L < 0.1 * S -> 'Abrupt', else 'Gradual'
            is_abrupt = (theta >= self.theta_severe_cutoff) and (drift_range_L < (0.1 * self.chunk_size_s))
            drift_type = "Abrupt" if is_abrupt else "Gradual"

            # 8. Adaptive drift boundary delta update (Eq. 7)
            if drift_type == "Abrupt":
                next_delta = 0.1
            else:
                next_delta = 0.3

            self.current_delta = next_delta

        return DriftDetectionResult(
            drift_detected=drift_confirmed,
            drift_type=drift_type,
            theta=theta,
            drift_score_max=s_max,
            num_drifted_features=num_drifted,
            total_features=D,
            drifted_features=drifted_features,
            drift_start=drift_start,
            drift_end=drift_end,
            drift_range_L=drift_range_L,
            delta=delta,
            next_delta=next_delta,
            is_warning=is_warning,
            is_severe=is_severe,
        )

    def get_memory_mb(self) -> float:
        """Returns physical memory occupied by historical chunks buffer in MB."""
        total_bytes = sum(c.nbytes for c in self.history_chunks)
        return float(total_bytes / (1024.0 * 1024.0))

    def reset(self) -> None:
        """Resets detector state and history buffer."""
        self.history_chunks = []
        self.current_delta = self.delta_0
