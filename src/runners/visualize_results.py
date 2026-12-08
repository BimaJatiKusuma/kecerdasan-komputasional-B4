#!/usr/bin/env python3
"""
Decoupled Dynamic Adaptive Benchmark - Results Visualizer & SOTA Report Generator
Produces:
1. Multi-panel diagnostic figures comparing Baselines vs Proposed Hybrids (+ASP) vs SOTA.
2. Formatted Markdown and LaTeX tables for the research paper.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = CURRENT_DIR.parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from evaluation.statistical_tests import (
    compute_robustness_index,
    run_friedman_test,
    run_wilcoxon_posthoc,
)


def plot_comprehensive_comparisons(df_runs: pd.DataFrame, output_png: Path) -> None:
    """
    Generates a 2x2 multi-panel diagnostic figure:
    1. Prequential Accuracy Comparison (Baseline vs +ASP vs SOTA)
    2. Concept Drift Recovery Time (RT) & Degradation Fraction (FTDE)
    3. Cohen's Kappa Agreement
    4. Granular Execution Latency vs Physical RAM Footprint
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    model_order = [
        "DT", "DT+ASP",
        "SVM", "SVM+ASP",
        "ANN", "ANN+ASP",
        "HAT", "ARF", "BELS", "DACD"
    ]
    available_models = [m for m in model_order if m in df_runs["model_name"].unique()]
    if not available_models:
        available_models = sorted(df_runs["model_name"].unique())

    # Color palette
    colors = []
    for m in available_models:
        if "+ASP" in m:
            colors.append("#1A73E8")  # Highlight proposed hybrids in Google Blue
        elif m in ("DT", "SVM", "ANN"):
            colors.append("#BDC1C6")  # Pure baselines in subtle grey
        else:
            colors.append("#34A853")  # SOTA in Green

    # Panel 1: Prequential Accuracy (Avgracc_eval %)
    ax1 = axes[0, 0]
    acc_summary = df_runs.groupby("model_name")["avg_racc_eval"].mean().reindex(available_models) * 100.0
    acc_std = df_runs.groupby("model_name")["avg_racc_eval"].std().reindex(available_models).fillna(0.0) * 100.0

    bars1 = ax1.bar(available_models, acc_summary, yerr=acc_std, capsize=4, color=colors, alpha=0.85, edgecolor="black")
    ax1.set_ylabel("Prequential Accuracy (eval 2..T) (%)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Predictive Accuracy: Baseline vs Hybrid (+ASP) vs SOTA", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(available_models)))
    ax1.set_xticklabels(available_models, rotation=35, ha="right", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Highlight +ASP gains
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.2, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Drift Recovery Time & FTDE
    ax2 = axes[0, 1]
    rt_summary = df_runs.groupby("model_name")["mean_recovery_time_chunks"].mean().reindex(available_models)
    ftde_summary = df_runs.groupby("model_name")["ftde"].mean().reindex(available_models) * 100.0

    x = np.arange(len(available_models))
    width = 0.38
    ax2.bar(x - width/2, rt_summary, width, label="Recovery Time (chunks)", color="#EA4335", alpha=0.8, edgecolor="black")
    ax2.set_ylabel("Recovery Time (chunks)", color="#EA4335", fontsize=11, fontweight="bold")
    ax2.set_title("B. Concept Drift Resilience: Recovery Time & Degradation Ratio", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(available_models, rotation=35, ha="right", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(x, ftde_summary, marker="o", color="#8430CE", linewidth=2.0, markersize=6, label="Degradation Time FTDE (%)")
    ax2_twin.set_ylabel("FTDE (%)", color="#8430CE", fontsize=11, fontweight="bold")
    ax2_twin.tick_params(axis="y", labelcolor="#8430CE")

    # Panel 3: Cohen's Kappa Agreement
    ax3 = axes[1, 0]
    kappa_summary = df_runs.groupby("model_name")["avg_kappa_eval"].mean().reindex(available_models)
    ax3.bar(available_models, kappa_summary, color="#FBBC04", alpha=0.85, edgecolor="black")
    ax3.set_ylabel(r"Cohen's Kappa ($\kappa$)", fontsize=11, fontweight="bold")
    ax3.set_title(r"C. Agreement Under Class Imbalance: Cohen's Kappa ($\kappa_{eval}$)", fontsize=12, fontweight="bold")
    ax3.set_xticks(range(len(available_models)))
    ax3.set_xticklabels(available_models, rotation=35, ha="right", fontsize=10, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 4: Latency & Memory Footprint
    ax4 = axes[1, 1]
    train_lat = df_runs.groupby("model_name")["avg_train_latency_ms"].mean().reindex(available_models)
    infer_lat = df_runs.groupby("model_name")["avg_infer_latency_ms"].mean().reindex(available_models)
    ram_mb = df_runs.groupby("model_name")["peak_ram_mb"].mean().reindex(available_models)

    ax4.bar(x - width/2, train_lat, width, label="Train/Adapt Latency (ms)", color="#F9AB00", alpha=0.85, edgecolor="black")
    ax4.bar(x + width/2, infer_lat, width, label="Infer Latency (ms)", color="#185ABC", alpha=0.85, edgecolor="black")
    ax4.set_ylabel("Latency per Chunk (ms)", fontsize=11, fontweight="bold")
    ax4.set_title("D. Granular Execution Latency vs Physical RAM Footprint", fontsize=12, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(available_models, rotation=35, ha="right", fontsize=10, fontweight="bold")
    ax4.set_ylim(0, max(float(train_lat.max()), float(infer_lat.max())) * 1.22)
    ax4.legend(loc="upper left", framealpha=0.92)
    ax4.grid(True, linestyle="--", alpha=0.4)

    ax4_twin = ax4.twinx()
    ax4_twin.plot(x, ram_mb, marker="s", color="#137333", linestyle="--", linewidth=1.8, label="Peak RAM (MB)")
    ax4_twin.set_ylabel("Peak RAM (MB)", color="#137333", fontsize=11, fontweight="bold")
    ax4_twin.tick_params(axis="y", labelcolor="#137333")
    ax4_twin.set_ylim(0, float(ram_mb.max()) * 1.18)
    ax4_twin.legend(loc="upper right", framealpha=0.92)

    plt.suptitle("Fase 4: Decoupled Adaptive Hybrid Framework Benchmark Evaluation", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved diagnostic multi-panel figure to: {output_png}")


def generate_sota_markdown_table(df_runs: pd.DataFrame, output_md: Path) -> None:
    """Generates a comprehensive SOTA benchmark table in GitHub Markdown format."""
    grouped = df_runs.groupby("model_name").agg({
        "avg_racc_eval": ["mean", "std"],
        "fin_cacc": "mean",
        "avg_kappa_eval": "mean",
        "mean_recovery_time_chunks": "mean",
        "ftde": "mean",
        "pde": "mean",
        "avg_chunk_latency_ms": "mean",
        "peak_ram_mb": "mean",
    })

    grouped.columns = [
        "Avg_Racc_Eval", "Std_Racc", "Fin_Cacc",
        "Kappa_Eval", "RT_chunks", "FTDE", "PDE",
        "Chunk_Latency_ms", "Peak_RAM_MB"
    ]
    grouped = grouped.sort_values(by="Avg_Racc_Eval", ascending=False)

    lines = [
        "# Benchmark SOTA & Hybrid Decoupled Framework Comparison",
        "",
        "| Model | Category | Avgracc_eval (%) | Fincacc (%) | Kappa | RT (chunks) | FTDE (%) | Latency (ms) | Peak RAM (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for model, row in grouped.iterrows():
        if "+ASP" in model:
            cat = "**Proposed Hybrid**"
        elif model in ("DT", "SVM", "ANN"):
            cat = "Pure Baseline"
        else:
            cat = "SOTA Baseline"

        line = (
            f"| **{model}** | {cat} | "
            f"**{row['Avg_Racc_Eval']*100:.2f}%** +/- {row['Std_Racc']*100:.2f}% | "
            f"{row['Fin_Cacc']*100:.2f}% | "
            f"{row['Kappa_Eval']:.3f} | "
            f"{row['RT_chunks']:.2f} | "
            f"{row['FTDE']*100:.1f}% | "
            f"{row['Chunk_Latency_ms']:.1f} | "
            f"{row['Peak_RAM_MB']:.1f} |"
        )
        lines.append(line)

    md_content = "\n".join(lines)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved SOTA benchmark markdown table to: {output_md}")


def plot_dataset_realtime_curves(
    dataset_name: str,
    stream_seed: int,
    chunks_dir: Path,
    output_png: Path,
) -> None:
    """
    Generates a multi-panel grid of real-time accuracy (racc_t) curves for all 10 models,
    annotating drift occurrences with red 'x' markers (severe theta >= 3.0) and orange diamonds (warning theta >= 1.5),
    matching and exceeding the visual reporting from Pengujian_Skenario.ipynb.
    """
    model_order = [
        ("DT", "DT+ASP"),
        ("SVM", "SVM+ASP"),
        ("ANN", "ANN+ASP"),
        ("HAT", "ARF"),
        ("BELS", "DACD"),
    ]
    nrows = len(model_order)
    ncols = 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharex=True, sharey=True)

    color_map = {
        "DT": "#5F6368", "DT+ASP": "#1A73E8",
        "SVM": "#5F6368", "SVM+ASP": "#1A73E8",
        "ANN": "#5F6368", "ANN+ASP": "#1A73E8",
        "HAT": "#34A853", "ARF": "#137333",
        "BELS": "#E37400", "DACD": "#D93025",
    }

    any_plotted = False

    for r, (m_left, m_right) in enumerate(model_order):
        for c, m in enumerate([m_left, m_right]):
            ax = axes[r, c]
            tag = f"{dataset_name}_{m}_s{stream_seed}_m42".replace("+", "plus")
            csv_path = chunks_dir / f"{tag}_chunks.csv"

            if not csv_path.exists():
                ax.set_title(f"{m} (No run data)", fontsize=10, color="gray")
                ax.grid(alpha=0.3)
                continue

            df = pd.read_csv(csv_path)
            any_plotted = True
            col = color_map.get(m, "#1A73E8")

            # Realtime accuracy racc_t
            ax.plot(df["chunk_idx"], df["racc"] * 100.0, marker="o", markersize=2.5,
                    linewidth=1.4, color=col, label=r"$racc_t$")

            # Cumulative accuracy cacc_t
            ax.plot(df["chunk_idx"], df["cacc"] * 100.0, linestyle="--", linewidth=1.2,
                    color="#80868B", alpha=0.8, label=r"$cacc_t$")

            # Moving degradation threshold (0.95 * baseline)
            if "degradation_threshold" in df.columns:
                ax.plot(df["chunk_idx"], df["degradation_threshold"] * 100.0,
                        linestyle=":", linewidth=1.1, color="#EA4335", alpha=0.6, label="Threshold (0.95x)")

            # Severe drift alarms (theta >= 3.0) -> Red 'x'
            severe_alarms = df[df["is_severe"] == True]
            if len(severe_alarms) > 0:
                ax.scatter(
                    severe_alarms["chunk_idx"],
                    severe_alarms["racc"] * 100.0,
                    marker="x", s=45, color="red", linewidths=1.8, zorder=6,
                    label=f"Severe Alarm ({len(severe_alarms)})",
                )

            # Warning alarms (theta >= 1.5 and < 3.0) -> Orange diamond
            warn_alarms = df[(df["is_warning"] == True) & (df["is_severe"] == False)]
            if len(warn_alarms) > 0:
                ax.scatter(
                    warn_alarms["chunk_idx"],
                    warn_alarms["racc"] * 100.0,
                    marker="d", s=30, color="orange", edgecolors="black", linewidths=0.8, zorder=5,
                    label=f"Warning ({len(warn_alarms)})",
                )

            mean_eval = df["racc"].iloc[1:].mean() * 100.0 if len(df) > 1 else df["racc"].mean() * 100.0
            ax.set_title(f"{m} | Avg racc(eval): {mean_eval:.2f}% | Chunks: {len(df)}", fontsize=10, fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="lower right")

    if not any_plotted:
        plt.close()
        return

    fig.suptitle(
        f"Real-Time Prequential Accuracy & Concept Drift Tracking: {dataset_name} (Seed {stream_seed})\n"
        f"[Garis solid = racc_t, Putus-putus = cacc_t, Titik Merah 'x' = Alarm Drift Berat (\u03b8 \u2265 3.0)]",
        fontsize=13,
        fontweight="bold",
    )
    fig.supxlabel("Chunk Index (Chunk Size S = 500)", fontsize=11, fontweight="bold")
    fig.supylabel("Akurasi (%)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_png, dpi=180)
    plt.close()
    print(f"Saved real-time accuracy trajectory grid to: {output_png}")


def plot_paired_hybrid_overlays(
    dataset_name: str,
    stream_seed: int,
    chunks_dir: Path,
    output_png: Path,
) -> None:
    """
    Direct head-to-head trajectory overlays:
    Panel 1: Decision Tree (DT vs DT+ASP)
    Panel 2: Online SVM (SVM vs SVM+ASP)
    Panel 3: Online ANN (ANN vs ANN+ASP)
    Panel 4: Best Hybrid vs Top SOTA (ARF, HAT, DACD)
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)

    pairs = [
        ("DT", "DT+ASP", axes[0, 0], "A. Decision Tree Family: Pure DT vs DT+ASP"),
        ("SVM", "SVM+ASP", axes[0, 1], "B. Online SVM Family: Pure SVM vs SVM+ASP"),
        ("ANN", "ANN+ASP", axes[1, 0], "C. Online ANN Family: Pure ANN vs ANN+ASP"),
    ]

    drift_chunks = set()

    for base, hybrid, ax, title in pairs:
        tag_b = f"{dataset_name}_{base}_s{stream_seed}_m42".replace("+", "plus")
        tag_h = f"{dataset_name}_{hybrid}_s{stream_seed}_m42".replace("+", "plus")

        p_b = chunks_dir / f"{tag_b}_chunks.csv"
        p_h = chunks_dir / f"{tag_h}_chunks.csv"

        if p_b.exists():
            df_b = pd.read_csv(p_b)
            ax.plot(df_b["chunk_idx"], df_b["racc"] * 100.0, color="#80868B",
                    linewidth=1.5, linestyle="--", label=f"{base} (Pure)")
            for c in df_b[df_b["is_severe"] == True]["chunk_idx"]:
                drift_chunks.add(c)

        if p_h.exists():
            df_h = pd.read_csv(p_h)
            ax.plot(df_h["chunk_idx"], df_h["racc"] * 100.0, color="#1A73E8",
                    linewidth=2.0, linestyle="-", label=f"{hybrid} (Proposed)")
            for c in df_h[df_h["is_severe"] == True]["chunk_idx"]:
                drift_chunks.add(c)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # Panel 4: SOTA vs Best Hybrid
    ax4 = axes[1, 1]
    sota_models = [("ANN+ASP", "#1A73E8", "-"), ("ARF", "#137333", "-."), ("HAT", "#34A853", ":"), ("DACD", "#D93025", "-")]
    for sm, color, ls in sota_models:
        tag_s = f"{dataset_name}_{sm}_s{stream_seed}_m42".replace("+", "plus")
        p_s = chunks_dir / f"{tag_s}_chunks.csv"
        if p_s.exists():
            df_s = pd.read_csv(p_s)
            ax4.plot(df_s["chunk_idx"], df_s["racc"] * 100.0, color=color,
                    linewidth=1.7, linestyle=ls, label=sm)

    ax4.set_title("D. Proposed Hybrid vs SOTA Leaders (ARF, HAT, DACD)", fontsize=11, fontweight="bold")
    ax4.grid(alpha=0.3)
    ax4.legend(loc="lower right", fontsize=8)

    # Highlight severe drift chunks with vertical dashed lines across all subplots
    for ax in axes.flat:
        for dc in sorted(drift_chunks):
            ax.axvline(x=dc, color="red", linestyle=":", alpha=0.5, linewidth=1.2)

    fig.suptitle(
        f"Head-to-Head Decoupled Adaptive Impact: {dataset_name} (Stream Seed {stream_seed})\n"
        f"[Garis Putus-Putus Abu = Baseline Murni, Garis Biru Tebal = Hybrid +ASP Usulan, Garis Vertikal Merah = Drift]",
        fontsize=13,
        fontweight="bold",
    )
    fig.supxlabel("Chunk Index (Chunk Size S = 500)", fontsize=11, fontweight="bold")
    fig.supylabel("Akurasi Real-Time (%)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_png, dpi=180)
    plt.close()
    print(f"Saved paired hybrid overlay comparisons to: {output_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs_csv",
        type=str,
        default=str(BENCHMARK_DIR / "results" / "summaries" / "all_benchmark_runs.csv"),
        help="Path to consolidated benchmark runs CSV",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(BENCHMARK_DIR / "results"),
        help="Output directory",
    )
    args = parser.parse_args()

    csv_path = Path(args.runs_csv)
    if not csv_path.exists():
        print(f"Error: Runs CSV not found at {csv_path}. Run runners/run_benchmark.py first.")
        return

    df_runs = pd.read_csv(csv_path)
    out_dir = Path(args.output_dir)
    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    chunks_dir = out_dir / "chunks"

    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global SOTA Table and 4-Panel Diagnostic Comparison
    plot_comprehensive_comparisons(df_runs, plots_dir / "accuracy_and_resilience_panel.png")
    generate_sota_markdown_table(df_runs, tables_dir / "sota_comparison_table.md")

    # 1b. Statistical Significance: Robustness Index (Eq. 29/31), Friedman Test, Wilcoxon-Holm
    print("\n" + "=" * 80)
    print("UPDATING STATISTICAL SIGNIFICANCE & SOTA RANKINGS")
    print("=" * 80)
    try:
        r_alg_df = compute_robustness_index(df_runs, metric_col="avg_racc_eval")
        r_alg_csv = tables_dir / "robustness_index_ranking.csv"
        r_alg_df.to_csv(r_alg_csv)
        print("\nRobustness Index (R_ALG Eq. 29/31) Ranking:")
        print(r_alg_df.to_string())

        f_stat, f_pval, mean_ranks = run_friedman_test(df_runs, metric_col="avg_racc_eval")
        print(f"\nFriedman Test: Chi2={f_stat:.4f}, p-value={f_pval:.4e}")
        print("Mean Ranks:")
        print(mean_ranks.to_string())

        # Save Friedman Test results
        with open(tables_dir / "friedman_test_results.txt", "w", encoding="utf-8") as f:
            f.write(f"Friedman Test across canonical datasets:\n")
            f.write(f"Chi-square statistic: {f_stat:.6f}\n")
            f.write(f"p-value: {f_pval:.6e}\n\n")
            f.write("Mean Ranks:\n")
            f.write(mean_ranks.to_string())
            f.write("\n")

        ctrl = "ANN+ASP" if "ANN+ASP" in df_runs["model_name"].values else df_runs["model_name"].iloc[0]
        wilcoxon_df = run_wilcoxon_posthoc(df_runs, control_model=ctrl, metric_col="avg_racc_eval")
        wilcox_csv = tables_dir / f"wilcoxon_posthoc_{ctrl}.csv"
        wilcoxon_df.to_csv(wilcox_csv, index=False)
        print(f"\nPost-hoc Wilcoxon Signed-Rank vs {ctrl} (with Holm correction):")
        print(wilcoxon_df.to_string())
    except Exception as e:
        print(f"Statistical tests computation warning: {e}")

    # 2. Per-Dataset Real-Time Accuracy Trajectory Curves with Drift Tracking
    unique_scenarios = df_runs[["dataset_name", "stream_seed"]].drop_duplicates().values
    for ds_name, s_seed in unique_scenarios:
        # 10-Model Real-Time Grid
        grid_png = plots_dir / f"plot_{ds_name}_s{s_seed}_realtime_curves.png"
        plot_dataset_realtime_curves(
            dataset_name=ds_name,
            stream_seed=int(s_seed),
            chunks_dir=chunks_dir,
            output_png=grid_png,
        )

        # Head-to-Head Baseline vs Hybrid Overlay
        overlay_png = plots_dir / f"plot_{ds_name}_s{s_seed}_hybrid_comparison.png"
        plot_paired_hybrid_overlays(
            dataset_name=ds_name,
            stream_seed=int(s_seed),
            chunks_dir=chunks_dir,
            output_png=overlay_png,
        )


if __name__ == "__main__":
    main()
