"""
Decoupled Dynamic Adaptive Benchmark - Statistical Significance & Generalization Analysis
Implements:
1. Robustness Index R_ALG (Eq. 29/31 in Qi et al., 2026)
2. Friedman Test for ranking across benchmark scenarios
3. Post-hoc Wilcoxon Signed-Rank Test with Holm-Bonferroni correction
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import scipy.stats as stats


def compute_robustness_index(df_results: pd.DataFrame, metric_col: str = "avg_racc_eval") -> pd.DataFrame:
    """
    Computes Robustness Index R_ALG according to Eq. 29/31 in Qi et al., 2026:
        R_ALG(DS) = racc_ALG(DS) / min_M(racc_M(DS))
        R_ALG_overall = sum_{i=1}^N R_ALG(DS_i)
    
    Expects df_results to have columns: ['dataset_name', 'model_name', metric_col].
    """
    pivot = df_results.pivot_table(index="dataset_name", columns="model_name", values=metric_col, aggfunc="mean")
    min_per_ds = pivot.min(axis=1)

    # R_ALG(DS)
    r_matrix = pivot.divide(min_per_ds, axis=0)

    # Overall sum
    overall_r = r_matrix.sum(axis=0).to_frame(name="R_ALG_overall")
    overall_r["Mean_Rank"] = pivot.rank(axis=1, ascending=False).mean(axis=0)
    overall_r["Avg_Accuracy"] = pivot.mean(axis=0)
    overall_r = overall_r.sort_values(by="R_ALG_overall", ascending=False)
    return overall_r


def run_friedman_test(
    df_results: pd.DataFrame,
    metric_col: str = "avg_racc_eval",
    higher_is_better: bool = True,
) -> Tuple[float, float, pd.Series]:
    """
    Executes Friedman Non-Parametric Test across datasets for all models.
    Returns: (statistic, p_value, mean_ranks).
    """
    pivot = df_results.pivot_table(index="dataset_name", columns="model_name", values=metric_col, aggfunc="mean")
    # Drop any model or dataset with missing values
    pivot = pivot.dropna(axis=0).dropna(axis=1)

    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return 0.0, 1.0, pd.Series(dtype=float)

    # Ranks: best model gets rank 1
    ranks = pivot.rank(axis=1, ascending=not higher_is_better)
    mean_ranks = ranks.mean(axis=0).sort_values()

    # Scipy friedmanchisquare takes samples per group
    args = [pivot[col].to_numpy() for col in pivot.columns]
    stat, p_val = stats.friedmanchisquare(*args)

    return float(stat), float(p_val), mean_ranks


def run_bonferroni_dunn_posthoc(
    df_results: pd.DataFrame,
    control_model: str = "ANN+ASP",
    metric_col: str = "avg_racc_eval",
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Bonferroni-Dunn Post-Hoc Test (Demsar, 2006, Section 3.2.2) comparing a single
    control classifier against all other (k - 1) classifiers across N datasets.

    Two-tailed critical difference:
        SE = sqrt(k * (k + 1) / (6 * N))
        q_alpha = Phi^{-1}(1 - alpha / (2 * (k - 1)))
        CD = q_alpha * SE

    Returns:
        (df_posthoc, meta_dict)
    """
    pivot = df_results.pivot_table(index="dataset_name", columns="model_name", values=metric_col, aggfunc="mean")
    pivot = pivot.dropna(axis=0).dropna(axis=1)

    if control_model not in pivot.columns:
        raise ValueError(f"Control model '{control_model}' not found in pivot columns: {pivot.columns.tolist()}")

    n_datasets, k_models = pivot.shape
    if n_datasets < 2 or k_models < 2:
        raise ValueError(f"Need at least 2 datasets and 2 models; got N={n_datasets}, k={k_models}.")

    ranks = pivot.rank(axis=1, ascending=not higher_is_better)
    mean_ranks = ranks.mean(axis=0)
    ctrl_rank = float(mean_ranks[control_model])

    se = float(np.sqrt(k_models * (k_models + 1.0) / (6.0 * n_datasets)))
    q_alpha = float(stats.norm.ppf(1.0 - alpha / (2.0 * (k_models - 1))))
    cd = float(q_alpha * se)

    rows = []
    for model in mean_ranks.sort_values().index:
        if model == control_model:
            continue
        comp_rank = float(mean_ranks[model])
        # Positive rank_diff means control_model has better (smaller) rank than competitor
        rank_diff = comp_rank - ctrl_rank
        abs_diff = abs(rank_diff)
        z_stat = rank_diff / se
        p_raw = float(2.0 * stats.norm.sf(abs(z_stat)))
        p_bd = float(min(1.0, p_raw * (k_models - 1)))
        is_sig = bool(abs_diff > cd)

        if is_sig and rank_diff > 0:
            conclusion = f"{control_model} unggul signifikan"
        elif is_sig and rank_diff < 0:
            conclusion = f"{model} unggul signifikan"
        else:
            conclusion = "Tidak berbeda signifikan"

        rows.append({
            "Control": control_model,
            "Competitor": model,
            "Avg_Rank_Control": round(ctrl_rank, 4),
            "Avg_Rank_Competitor": round(comp_rank, 4),
            "Rank_Diff": round(rank_diff, 4),
            "Abs_Rank_Diff": round(abs_diff, 4),
            "z_stat": round(z_stat, 4),
            "p_raw": round(p_raw, 6),
            "p_bonferroni_dunn": round(p_bd, 6),
            "CD_alpha": round(cd, 4),
            "Significant": is_sig,
            "Conclusion": conclusion,
        })

    df_posthoc = pd.DataFrame(rows)
    meta = {
        "n_datasets": int(n_datasets),
        "k_models": int(k_models),
        "alpha": float(alpha),
        "se": se,
        "q_alpha": q_alpha,
        "cd": cd,
        "control_rank": ctrl_rank,
    }
    return df_posthoc, meta


def run_wilcoxon_posthoc(
    df_results: pd.DataFrame,
    control_model: str,
    metric_col: str = "avg_racc_eval",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Pairwise Wilcoxon Signed-Rank Test of control_model against all other models across datasets,
    with Holm-Bonferroni step-down correction.
    """
    pivot = df_results.pivot_table(index="dataset_name", columns="model_name", values=metric_col, aggfunc="mean")
    pivot = pivot.dropna(axis=0)

    if control_model not in pivot.columns:
        raise ValueError(f"Control model '{control_model}' not found in pivot columns: {pivot.columns.tolist()}")

    ctrl_vals = pivot[control_model].to_numpy()
    comparisons = []

    for model in pivot.columns:
        if model == control_model:
            continue
        comp_vals = pivot[model].to_numpy()
        diff = ctrl_vals - comp_vals

        if np.all(diff == 0):
            stat, p_val = 0.0, 1.0
        else:
            try:
                res = stats.wilcoxon(ctrl_vals, comp_vals, alternative="two-sided")
                stat, p_val = float(res.statistic), float(res.pvalue)
            except Exception:
                stat, p_val = 0.0, 1.0

        mean_diff = float(np.mean(diff))
        comparisons.append({
            "Comparison": f"{control_model} vs {model}",
            "Competitor": model,
            "Mean_Diff": mean_diff,
            "Statistic": stat,
            "p_raw": p_val,
        })

    df_comp = pd.DataFrame(comparisons)
    if df_comp.empty:
        return df_comp

    # Holm-Bonferroni correction
    df_comp = df_comp.sort_values(by="p_raw", ascending=True).reset_index(drop=True)
    m = len(df_comp)
    df_comp["p_holm"] = [min(1.0, df_comp.loc[i, "p_raw"] * (m - i)) for i in range(m)]

    # Enforce monotonicity
    for i in range(1, m):
        df_comp.loc[i, "p_holm"] = max(df_comp.loc[i, "p_holm"], df_comp.loc[i - 1, "p_holm"])

    df_comp["Significant"] = df_comp["p_holm"] < alpha
    return df_comp


def generate_statistical_report(
    df_results: pd.DataFrame,
    control_model: str = "ANN+ASP",
    metric_col: str = "avg_racc_eval",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Generates complete statistical analysis dictionary and markdown summary."""
    r_alg_df = compute_robustness_index(df_results, metric_col=metric_col)
    f_stat, f_pval, mean_ranks = run_friedman_test(df_results, metric_col=metric_col)
    bd_df, bd_meta = run_bonferroni_dunn_posthoc(
        df_results,
        control_model=control_model,
        metric_col=metric_col,
        alpha=alpha,
    )
    wilcoxon_df = run_wilcoxon_posthoc(df_results, control_model=control_model, metric_col=metric_col, alpha=alpha)

    return {
        "robustness_index": r_alg_df.to_dict(orient="index"),
        "friedman_stat": f_stat,
        "friedman_pvalue": f_pval,
        "mean_ranks": mean_ranks.to_dict(),
        "bonferroni_dunn_meta": bd_meta,
        "bonferroni_dunn_posthoc": bd_df.to_dict(orient="records"),
        "wilcoxon_posthoc": wilcoxon_df.to_dict(orient="records"),
    }
