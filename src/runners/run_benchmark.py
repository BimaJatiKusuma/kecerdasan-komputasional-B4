#!/usr/bin/env python3
"""
Decoupled Dynamic Adaptive Benchmark - Automated Multi-Seed Streaming Runner
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

Executes benchmark experiments comparing:
1. 3 Baselines: DT, SVM, ANN
2. 3 Proposed Decoupled Hybrids: DT+ASP, SVM+ASP, ANN+ASP
3. 4 SOTA Baselines: HAT, ARF, BELS, DACD
Across synthetic and real-world concept drift streams with multi-seed stochasticity.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

# Setup package paths
CURRENT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = CURRENT_DIR.parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from evaluation.evaluator import StreamingEvaluator
from evaluation.metrics import RunMetricSummary
from evaluation.statistical_tests import (
    compute_robustness_index,
    run_friedman_test,
    run_wilcoxon_posthoc,
)
from models import ALL_MODEL_NAMES, build_model
from runners.data_loader import (
    SYNTHETIC_DATASETS,
    REAL_WORLD_DATASETS,
    ALL_10_DATASETS,
    get_available_datasets,
    load_benchmark_stream,
)


def run_single_experiment(
    dataset_name: str,
    model_name: str,
    stream_seed: int,
    model_seed: int,
    chunk_size: int,
    max_samples: Optional[int],
    output_dir: Path,
    resume: bool = True,
    verbose: bool = False,
) -> Dict:
    """Executes a single (dataset x model x stream_seed x model_seed) run with resume capability."""
    tag = f"{dataset_name}_{model_name}_s{stream_seed}_m{model_seed}".replace("+", "plus")
    chunks_csv = output_dir / "chunks" / f"{tag}_chunks.csv"
    summary_json = output_dir / "summaries" / f"{tag}_summary.json"

    if resume and chunks_csv.exists() and summary_json.exists():
        try:
            with open(summary_json, "r", encoding="utf-8") as f:
                saved_summary = json.load(f)
            print(f"  [Skipped] {tag} already completed (avg_racc_eval={saved_summary.get('avg_racc_eval', 0)*100:.2f}%)")
            return saved_summary
        except Exception:
            pass

    # 1. Load Data Stream
    X, y, num_classes, classes, desc = load_benchmark_stream(
        dataset_name=dataset_name,
        stream_seed=stream_seed,
        max_samples=max_samples,
    )

    # 2. Build Model
    model = build_model(
        model_name=model_name,
        seed=model_seed,
        num_classes=num_classes,
        classes=classes,
    )

    # 3. Evaluate Stream
    evaluator = StreamingEvaluator(chunk_size=chunk_size)
    summary, df_chunks = evaluator.evaluate_stream(
        model=model,
        X=X,
        y=y,
        dataset_name=dataset_name,
        stream_seed=stream_seed,
        model_seed=model_seed,
        verbose=verbose,
    )

    # 4. Save Outputs
    chunks_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)

    df_chunks.to_csv(chunks_csv, index=False)
    summary_dict = asdict(summary)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    print(
        f"  >> [{model_name:<7}] on {dataset_name:<11} (s{stream_seed}) | "
        f"racc_eval: {summary.avg_racc_eval*100:5.2f}% (+/-{summary.ci95_racc_eval*100:4.2f}%) | "
        f"fincacc: {summary.fin_cacc*100:5.2f}% | kappa: {summary.avg_kappa_eval:5.3f} | "
        f"RT: {summary.mean_recovery_time_chunks:4.1f} chk | FTDE: {summary.ftde:4.2f} | "
        f"chunk_lat: {summary.avg_chunk_latency_ms:4.1f}ms | time: {summary.total_runtime_sec:5.1f}s",
        flush=True,
    )

    return summary_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fase 4 Decoupled Dynamic Adaptive Streaming Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["DT", "DT+ASP", "SVM", "SVM+ASP", "ANN", "ANN+ASP", "HAT", "ARF", "BELS", "DACD"],
        help="Models to evaluate (or 'all', 'baselines', 'hybrids', 'sota')",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "Sea", "LED_abrupt", "LED_gradual", "RBFBlips", "Hyperplane", "Tree",
            "Electricity", "Weather", "Kddcup99", "Covertype"
        ],
        help="Datasets to evaluate (or 'synthetic', 'realworld', 'all')",
    )
    parser.add_argument(
        "--stream_seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Data stream stochastic seeds (e.g. 1 2 3)",
    )
    parser.add_argument(
        "--model_seed",
        type=int,
        default=42,
        help="Model initialization seed",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=500,
        help="Chunk size S (default: 500)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit number of samples per dataset (for rapid sanity checking)",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Parallel execution workers (-1 for all CPUs, 1 for serial)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(BENCHMARK_DIR / "results"),
        help="Root output directory for results",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Force recomputation instead of skipping completed runs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chunks").mkdir(exist_ok=True)
    (out_dir / "summaries").mkdir(exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    (out_dir / "plots").mkdir(exist_ok=True)

    # Resolve models
    if "all" in args.models:
        target_models = ALL_MODEL_NAMES
    elif "baselines" in args.models:
        target_models = ["DT", "SVM", "ANN"]
    elif "hybrids" in args.models:
        target_models = ["DT+ASP", "SVM+ASP", "ANN+ASP"]
    elif "sota" in args.models:
        target_models = ["HAT", "ARF", "BELS", "DACD"]
    else:
        target_models = args.models

    # Resolve datasets
    if "all" in args.datasets:
        target_datasets = get_available_datasets()
    elif "synthetic" in args.datasets:
        target_datasets = SYNTHETIC_DATASETS
    elif "realworld" in args.datasets:
        target_datasets = REAL_WORLD_DATASETS
    else:
        target_datasets = args.datasets

    print("=" * 80)
    print("FASE 4: DECOUPLED DYNAMIC ADAPTIVE HYBRID FRAMEWORK BENCHMARK")
    print(f"Models ({len(target_models)}): {target_models}")
    print(f"Datasets ({len(target_datasets)}): {target_datasets}")
    print(f"Stream Seeds ({len(args.stream_seeds)}): {args.stream_seeds} | Model Seed: {args.model_seed}")
    print(f"Chunk Size: {args.chunk_size} | Max Samples: {args.max_samples or 'Full'}")
    print(f"Workers: {args.n_jobs} | Output Dir: {out_dir}")
    print("=" * 80, flush=True)

    # Build tasks
    tasks = []
    for d in target_datasets:
        for m in target_models:
            for s in args.stream_seeds:
                tasks.append((d, m, s, args.model_seed))

    total_tasks = len(tasks)
    print(f"\nTotal Scheduled Runs: {total_tasks}\n")

    t_all_start = time.time()

    if args.n_jobs == 1:
        results = []
        for idx, (d, m, s, ms) in enumerate(tasks, start=1):
            print(f"[{idx}/{total_tasks}] Running {m} on {d} (seed {s})...")
            res = run_single_experiment(
                dataset_name=d,
                model_name=m,
                stream_seed=s,
                model_seed=ms,
                chunk_size=args.chunk_size,
                max_samples=args.max_samples,
                output_dir=out_dir,
                resume=not args.no_resume,
            )
            results.append(res)
    else:
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(run_single_experiment)(
                dataset_name=d,
                model_name=m,
                stream_seed=s,
                model_seed=ms,
                chunk_size=args.chunk_size,
                max_samples=args.max_samples,
                output_dir=out_dir,
                resume=not args.no_resume,
            )
            for d, m, s, ms in tasks
        )

    # Consolidate results DataFrame
    df_all = pd.DataFrame(results)
    runs_csv = out_dir / "summaries" / "all_benchmark_runs.csv"
    df_all.to_csv(runs_csv, index=False)
    print(f"\nSaved consolidated run metrics to: {runs_csv}")

    # Generate Statistical Analysis & SOTA Table
    print("\n" + "=" * 80)
    print("COMPUTING STATISTICAL SIGNIFICANCE & SOTA RANKINGS")
    print("=" * 80)

    try:
        r_alg_df = compute_robustness_index(df_all, metric_col="avg_racc_eval")
        r_alg_csv = out_dir / "tables" / "robustness_index_ranking.csv"
        r_alg_df.to_csv(r_alg_csv)
        print("\nRobustness Index (R_ALG Eq. 29/31) Ranking:")
        print(r_alg_df.to_string())

        f_stat, f_pval, mean_ranks = run_friedman_test(df_all, metric_col="avg_racc_eval")
        print(f"\nFriedman Test: Chi2={f_stat:.4f}, p-value={f_pval:.4e}")
        print("Mean Ranks:")
        print(mean_ranks.to_string())

        # If hybrid model present, run post-hoc Wilcoxon against best hybrid
        ctrl = "ANN+ASP" if "ANN+ASP" in df_all["model_name"].values else df_all["model_name"].iloc[0]
        wilcoxon_df = run_wilcoxon_posthoc(df_all, control_model=ctrl, metric_col="avg_racc_eval")
        wilcox_csv = out_dir / "tables" / f"wilcoxon_posthoc_{ctrl}.csv"
        wilcoxon_df.to_csv(wilcox_csv, index=False)
        print(f"\nPost-hoc Wilcoxon Signed-Rank vs {ctrl} (with Holm correction):")
        print(wilcoxon_df.to_string())
    except Exception as e:
        print(f"Note: Statistical ranking partial calculation: {e}")

    total_time = time.time() - t_all_start
    print(f"\nFase 4 Benchmark completed in {total_time:.2f} seconds ({total_time/60.0:.1f} minutes).")


if __name__ == "__main__":
    main()
