"""
Decoupled Dynamic Adaptive Benchmark - Evaluation Metrics Data Structures
Comprehensive streaming metric tracking:
- Prequential Accuracy & Agreement (racc, Avgracc_eval, Fincacc, acc_fade, Cohen's Kappa)
- Drift Dynamics & Resilience (Baseline tracking, theta, RT_chunks, RT_samples, PDE, FTDE, Episode profiling)
- Granular Execution Latency (Infer per chunk & per sample, Detect, Adapt/Train, Total p95)
- Physical Memory Footprint (Model memory, Buffer Wh, Peak RAM, Peak GPU VRAM)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.stats as stats
from sklearn.metrics import cohen_kappa_score


def safe_cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Cohen's Kappa safely, handling uniform/single-class edge cases."""
    if len(y_true) == 0:
        return 0.0
    arr_t = np.asarray(y_true).astype(str)
    arr_p = np.asarray(y_pred).astype(str)
    if np.array_equal(arr_t, arr_p):
        return 1.0
    try:
        val = cohen_kappa_score(arr_t, arr_p)
        return float(val) if not np.isnan(val) else 0.0
    except Exception:
        return 0.0


def calculate_ci95(data: np.ndarray) -> Tuple[float, float, float]:
    """Computes Mean, Standard Deviation, and 95% Confidence Interval margin."""
    n = len(data)
    mean = float(np.mean(data))
    std = float(np.std(data, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_crit = stats.t.ppf(0.975, df=n - 1)
        margin = float(t_crit * (std / np.sqrt(n)))
    else:
        margin = 0.0
    return mean, std, margin


@dataclass
class ChunkMetricRecord:
    """Per-chunk evaluation record saved to *_chunks.csv."""

    chunk_idx: int  # 1-based index (1..T)
    sample_start: int
    sample_end: int
    num_samples: int
    # Predictive & Agreement
    racc: float  # Real-time accuracy racc_t
    hits: int
    cacc: float  # Cumulative prequential accuracy
    fading_acc: float  # Fading factor prequential accuracy (alpha=0.99)
    kappa: float  # Chunk Cohen's Kappa
    cumulative_kappa: float
    # Drift Dynamics & Resilience
    baseline_acc: float  # Moving baseline
    degradation_threshold: float  # 0.95 * baseline
    is_degraded: bool  # racc < threshold
    drift_detected: bool
    drift_type: Optional[str]  # 'Abrupt', 'Gradual', or None
    theta: float  # Drift severity score
    is_warning: bool  # theta >= 1.5
    is_severe: bool  # theta >= 3.0
    num_augmented: int
    # Granular Latency Profiling (ms & us)
    infer_latency_ms: float
    infer_per_sample_us: float
    detect_latency_ms: float
    train_latency_ms: float
    chunk_total_latency_ms: float
    # Memory Footprint (MB)
    model_size_mb: float
    buffer_memory_mb: float
    ram_usage_mb: float
    gpu_vram_mb: float


@dataclass
class RunMetricSummary:
    """Overall multi-metric summary for a completed stream run, saved to *_summary.json."""

    model_name: str
    dataset_name: str
    stream_seed: int
    model_seed: int
    total_samples: int
    chunk_size: int
    total_chunks: int

    # A. Predictive & Agreement Metrics
    avg_racc_all: float
    avg_racc_eval: float  # Chunk 2..T (excluding warm-up chunk 1)
    std_racc_eval: float
    ci95_racc_eval: float
    fin_cacc: float
    fading_acc_final: float
    avg_kappa_eval: float
    fin_kappa: float

    # B. Drift Dynamics & Resilience
    total_drift_confirmed: int
    abrupt_drifts: int
    gradual_drifts: int
    warning_alarms: int  # theta >= 1.5
    severe_alarms: int  # theta >= 3.0
    mean_recovery_time_chunks: float
    mean_recovery_time_samples: float
    max_recovery_time_chunks: int
    pde: float  # Percentage of Degradation Episodes
    ftde: float  # Fraction of Time in Degradation Episodes
    num_degradation_episodes: int
    avg_degradation_duration_chunks: float
    max_degradation_depth: float

    # C. Granular Execution Latency
    avg_infer_latency_ms: float
    avg_infer_per_sample_us: float
    avg_detect_latency_ms: float
    avg_train_latency_ms: float
    avg_chunk_latency_ms: float
    p95_chunk_latency_ms: float
    total_runtime_sec: float

    # D. Physical Memory Footprint
    model_memory_mb: float
    historical_buffer_memory_mb: float
    peak_ram_mb: float
    peak_gpu_vram_mb: float
