"""
Decoupled Dynamic Adaptive Benchmark - Evaluation Package
"""

from .metrics import (
    ChunkMetricRecord,
    RunMetricSummary,
    safe_cohen_kappa,
    calculate_ci95,
)
from .evaluator import StreamingEvaluator
from .statistical_tests import (
    compute_robustness_index,
    run_friedman_test,
    run_bonferroni_dunn_posthoc,
    run_wilcoxon_posthoc,
    generate_statistical_report,
)

__all__ = [
    "ChunkMetricRecord",
    "RunMetricSummary",
    "safe_cohen_kappa",
    "calculate_ci95",
    "StreamingEvaluator",
    "compute_robustness_index",
    "run_friedman_test",
    "run_bonferroni_dunn_posthoc",
    "run_wilcoxon_posthoc",
    "generate_statistical_report",
]
