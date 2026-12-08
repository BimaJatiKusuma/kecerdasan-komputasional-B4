#!/usr/bin/env python3
"""
Friedman Test & Bonferroni-Dunn Post-Hoc Statistical Analysis Runner.

Menghitung:
1. Peringkat per dataset dan Average Ranking tiap model lintas multi-dataset.
2. Friedman Non-Parametric Test (chi2_F, p-value, dan Iman-Davenport F_F).
3. Bonferroni-Dunn Post-Hoc Test (Demsar, 2006) terhadap model kontrol pada tingkat
   signifikansi alpha (default: 0.05), lengkap dengan SE, q_alpha, Critical Difference (CD),
   z-statistic, p_raw, dan p_BD (terkoreksi Bonferroni).

Contoh penggunaan:
    python src/runners/run_statistical_tests.py
    python src/runners/run_statistical_tests.py --control ANN+ASP DACD --alpha 0.05
    python src/runners/run_statistical_tests.py --runs_csv results/summaries/all_benchmark_runs.csv --metric avg_racc_eval
    python src/runners/run_statistical_tests.py --metric pde --lower_is_better --control ANN+ASP
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import numpy as np
import pandas as pd
from scipy import stats

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
HANDOFF_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.statistical_tests import (  # noqa: E402
    run_bonferroni_dunn_posthoc,
    run_friedman_test,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Friedman Test and Bonferroni-Dunn Post-Hoc Test on benchmark results."
    )
    parser.add_argument(
        "--runs_csv",
        type=str,
        default=str(HANDOFF_DIR / "results" / "summaries" / "all_benchmark_runs.csv"),
        help="Path ke file CSV hasil benchmark (default: results/summaries/all_benchmark_runs.csv).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="avg_racc_eval",
        help="Nama kolom metrik yang diuji (default: avg_racc_eval).",
    )
    parser.add_argument(
        "--lower_is_better",
        action="store_true",
        help="Aktifkan jika nilai metrik lebih kecil berarti lebih baik (mis. pde, ftde, mean_recovery_time_chunks).",
    )
    parser.add_argument(
        "--control",
        nargs="+",
        default=["ANN+ASP", "DACD"],
        help="Satu atau lebih model kontrol untuk uji Bonferroni-Dunn (default: ANN+ASP DACD).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Tingkat signifikansi alpha (default: 0.05).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(HANDOFF_DIR / "results" / "tables"),
        help="Direktori penyimpanan hasil CSV dan Markdown (default: results/tables).",
    )
    return parser.parse_args()


def _safe_tag(name: str) -> str:
    return name.replace("+", "plus").replace(" ", "_")


def main() -> None:
    args = parse_args()
    runs_path = Path(args.runs_csv)
    if not runs_path.exists():
        raise FileNotFoundError(
            f"File hasil benchmark tidak ditemukan: {runs_path}\n"
            f"Jalankan src/runners/run_benchmark.py terlebih dahulu atau arahkan --runs_csv ke file yang benar."
        )

    df = pd.read_csv(runs_path)
    if args.metric not in df.columns:
        raise ValueError(f"Kolom metrik '{args.metric}' tidak ada di {runs_path}. Kolom tersedia: {df.columns.tolist()}")

    higher_is_better = not args.lower_is_better
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pivot mean metric per dataset (N datasets x k models)
    pivot = df.pivot_table(
        index="dataset_name",
        columns="model_name",
        values=args.metric,
        aggfunc="mean",
    ).dropna(axis=0).dropna(axis=1)

    n_datasets, k_models = pivot.shape
    ranks = pivot.rank(axis=1, ascending=not higher_is_better)

    # 2. Friedman Test
    chi2_f, p_friedman, mean_ranks = run_friedman_test(
        df,
        metric_col=args.metric,
        higher_is_better=higher_is_better,
    )
    df_chi2 = k_models - 1
    denom = n_datasets * (k_models - 1) - chi2_f
    if denom > 0:
        f_iman = ((n_datasets - 1) * chi2_f) / denom
        p_iman = float(stats.f.sf(f_iman, k_models - 1, (k_models - 1) * (n_datasets - 1)))
    else:
        f_iman, p_iman = float("inf"), 0.0

    friedman_sig = p_friedman < args.alpha

    print("=" * 84)
    print(f"FRIEDMAN TEST & BONFERRONI-DUNN POST-HOC ANALYSIS (metric={args.metric}, alpha={args.alpha})")
    print("=" * 84)
    print(f"Input CSV        : {runs_path}")
    print(f"Datasets (N)     : {n_datasets}")
    print(f"Models (k)       : {k_models}")
    print(f"Friedman chi2_F  : {chi2_f:.4f} (df = {df_chi2})")
    print(f"Friedman p-value : {p_friedman:.6f} ({'SIGNIFIKAN, p < alpha' if friedman_sig else 'TIDAK SIGNIFIKAN'})")
    print(f"Iman-Davenport F : {f_iman:.4f} (df = {df_chi2}, {(k_models - 1) * (n_datasets - 1)}; p = {p_iman:.6f})")
    print("\nAverage Ranking (1 = terbaik):")
    for pos, (model_name, avg_rank) in enumerate(mean_ranks.items(), start=1):
        avg_val = float(pivot[model_name].mean())
        val_str = f"{avg_val * 100:.2f}%" if args.metric in ("avg_racc_eval", "fin_cacc", "pde", "ftde") else f"{avg_val:.4f}"
        print(f"  {pos:2d}. {model_name:<10s} | Avg Rank = {avg_rank:5.2f} | Mean {args.metric} = {val_str}")

    # Save ranks CSV
    ranks_out = ranks.T.copy()
    ranks_out["Average_Rank"] = mean_ranks
    ranks_out[f"Mean_{args.metric}"] = pivot.mean(axis=0)
    ranks_out = ranks_out.sort_values("Average_Rank")
    ranks_csv = out_dir / "friedman_average_ranks.csv"
    ranks_out.to_csv(ranks_csv, index_label="model_name")

    # 3. Bonferroni-Dunn Post-Hoc Test for each requested control model
    md_lines: List[str] = [
        f"# Uji Statistik Friedman dan Post-Hoc Bonferroni-Dunn (`{args.metric}`)",
        "",
        "## 1. Ringkasan Uji Friedman",
        "",
        f"- **Jumlah dataset ($N$):** {n_datasets}",
        f"- **Jumlah model ($k$):** {k_models}",
        f"- **Tingkat signifikansi ($\\alpha$):** {args.alpha:.2f}",
        f"- **Statistik Friedman ($\\chi_F^2$):** {chi2_f:.4f} ($df = {df_chi2}$)",
        f"- **Nilai $p$ Friedman:** {p_friedman:.4f} ({'signifikan, $p < 0.05$' if friedman_sig else 'tidak signifikan'})",
        f"- **Iman-Davenport ($F_F$):** {f_iman:.4f} ($p = {p_iman:.4f}$)",
        "",
        "## 2. Peringkat Rata-rata (*Average Ranking*)",
        "",
        "| Peringkat | Model | Average Rank | Mean Metrik |",
        "|---:|---|---:|---:|",
    ]
    for pos, (model_name, avg_rank) in enumerate(mean_ranks.items(), start=1):
        avg_val = float(pivot[model_name].mean())
        val_str = f"{avg_val * 100:.2f}%" if args.metric in ("avg_racc_eval", "fin_cacc", "pde", "ftde") else f"{avg_val:.4f}"
        md_lines.append(f"| {pos} | {model_name} | {avg_rank:.2f} | {val_str} |")

    for ctrl in args.control:
        if ctrl not in pivot.columns:
            print(f"\n[Peringatan] Model kontrol '{ctrl}' tidak ditemukan di data, dilewati.")
            continue

        bd_df, bd_meta = run_bonferroni_dunn_posthoc(
            df,
            control_model=ctrl,
            metric_col=args.metric,
            alpha=args.alpha,
            higher_is_better=higher_is_better,
        )

        bd_csv = out_dir / f"bonferroni_dunn_{_safe_tag(ctrl)}.csv"
        bd_df.to_csv(bd_csv, index=False)

        print("\n" + "-" * 84)
        print(
            f"BONFERRONI-DUNN POST-HOC vs CONTROL: {ctrl} "
            f"(R_c = {bd_meta['control_rank']:.2f}, SE = {bd_meta['se']:.4f}, "
            f"q_{args.alpha} = {bd_meta['q_alpha']:.4f}, CD_{args.alpha} = {bd_meta['cd']:.4f})"
        )
        print("-" * 84)
        print(
            bd_df[
                [
                    "Competitor",
                    "Avg_Rank_Competitor",
                    "Rank_Diff",
                    "z_stat",
                    "p_raw",
                    "p_bonferroni_dunn",
                    "Significant",
                    "Conclusion",
                ]
            ].to_string(index=False)
        )
        print(f"Saved: {bd_csv}")

        md_lines += [
            "",
            f"## 3. Uji Post-Hoc Bonferroni-Dunn (Kontrol: `{ctrl}`)",
            "",
            f"- **Average Rank kontrol ($R_c$):** {bd_meta['control_rank']:.2f}",
            f"- **Standard Error ($SE = \\sqrt{{k(k+1)/(6N)}}$):** {bd_meta['se']:.4f}",
            f"- **Nilai kritis $q_{{{args.alpha:.2f}}}$ (dua arah, $k-1 = {k_models - 1}$ perbandingan):** {bd_meta['q_alpha']:.4f}",
            f"- **Critical Difference ($CD_{{{args.alpha:.2f}}} = q \\times SE$):** **{bd_meta['cd']:.4f}**",
            "",
            "| Pembanding | Avg Rank ($R_j$) | Selisih ($R_j - R_c$) | $z$ | $p_{\\text{raw}}$ | $p_{\\text{BD}}$ | Signifikan ($\\alpha=0.05$) | Keterangan |",
            "|---|---:|---:|---:|---:|---:|:---:|---|",
        ]
        for _, r in bd_df.iterrows():
            sig_label = "Ya" if r["Significant"] else "Tidak"
            md_lines.append(
                f"| {r['Competitor']} | {r['Avg_Rank_Competitor']:.2f} | {r['Rank_Diff']:+.2f} "
                f"| {r['z_stat']:+.3f} | {r['p_raw']:.4f} | {r['p_bonferroni_dunn']:.4f} "
                f"| {sig_label} | {r['Conclusion']} |"
            )

    summary_md = out_dir / "friedman_bonferroni_dunn_summary.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"Saved average ranks : {ranks_csv}")
    print(f"Saved summary report: {summary_md}")
    print("=" * 84)


if __name__ == "__main__":
    main()
