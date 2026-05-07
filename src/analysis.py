"""
Statistical analysis and figure generation for the DRY paper.

Reads scored metric CSVs and produces:
- Pareto frontier plots
- Loop-free length distributions
- Structure preservation comparisons
- Summary tables with confidence intervals
- Method comparison heatmaps
"""

import sys
import os
import json
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple

# Try to import matplotlib - may not be available on all systems
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not available, skipping figure generation")


def load_results(artifacts_dir: str) -> pd.DataFrame:
    """Load the most recent metrics CSV."""
    metrics_dir = Path(artifacts_dir) / "metrics"
    csvs = sorted(metrics_dir.glob("metrics_*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No metrics CSVs found in {metrics_dir}")
    print(f"Loading: {csvs[-1]}")
    return pd.read_csv(csvs[-1])


def bootstrap_ci(data: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float, float]:
    """Paired bootstrap confidence interval."""
    if len(data) == 0:
        return 0.0, 0.0, 0.0
    means = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        means.append(np.mean(sample))
    means = np.sort(means)
    alpha = (1 - ci) / 2
    lo = means[int(alpha * n_bootstrap)]
    hi = means[int((1 - alpha) * n_bootstrap)]
    return np.mean(data), lo, hi


def compute_effect_size(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size."""
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled_std


def macro_family_balanced(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Compute family-balanced macro average."""
    family_means = df.groupby(["method_id", "prompt_family"])[metric].mean().reset_index()
    macro = family_means.groupby("method_id")[metric].mean().reset_index()
    macro.columns = ["method_id", f"{metric}_macro"]
    return macro


def generate_summary_table(df: pd.DataFrame, output_dir: str):
    """Generate the main benchmark results table (Table 3)."""
    metrics = ["ser_at_4", "mmsl", "rep_4", "loop_free_length", "distinct_4", "compression_ratio"]
    available = [m for m in metrics if m in df.columns]

    # Per method, per model
    summary_rows = []
    for method_id in df["method_id"].unique():
        mdf = df[df["method_id"] == method_id]
        row = {"method_id": method_id, "n_samples": len(mdf)}
        for metric in available:
            vals = mdf[metric].dropna().values
            mean, lo, hi = bootstrap_ci(vals)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    out_path = Path(output_dir) / "tables" / "table3_main_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"Table 3 saved: {out_path}")

    # Macro family-balanced view
    macro_rows = []
    for metric in available:
        macro = macro_family_balanced(df, metric)
        for _, mrow in macro.iterrows():
            macro_rows.append({
                "method_id": mrow["method_id"],
                "metric": metric,
                "macro_mean": mrow[f"{metric}_macro"],
            })
    macro_df = pd.DataFrame(macro_rows)
    macro_path = Path(output_dir) / "tables" / "table6_macro_vs_micro.csv"
    macro_df.to_csv(macro_path, index=False, float_format="%.4f")
    print(f"Table 6 saved: {macro_path}")

    return summary_df


def generate_copy_table(df: pd.DataFrame, output_dir: str):
    """Table 4: necessary repetition and exact copy results."""
    copy_df = df[df["prompt_family"].isin(["exact_copy_quote", "necessary_repetition"])]
    if copy_df.empty:
        print("No copy/repetition prompts found, skipping Table 4")
        return

    rows = []
    for method_id in copy_df["method_id"].unique():
        mdf = copy_df[copy_df["method_id"] == method_id]
        row = {"method_id": method_id}

        if "exact_span_accuracy" in mdf.columns:
            esa = mdf["exact_span_accuracy"].dropna().values
            if len(esa) > 0:
                mean, lo, hi = bootstrap_ci(esa)
                row["exact_span_accuracy_mean"] = mean
                row["exact_span_accuracy_ci"] = f"[{lo:.3f}, {hi:.3f}]"

        if "normalized_edit_distance" in mdf.columns:
            ned = mdf["normalized_edit_distance"].dropna().values
            if len(ned) > 0:
                mean, lo, hi = bootstrap_ci(ned)
                row["ned_mean"] = mean

        # Loop metrics on these prompts specifically
        for m in ["ser_at_4", "distinct_4"]:
            if m in mdf.columns:
                vals = mdf[m].dropna().values
                if len(vals) > 0:
                    row[f"{m}_mean"] = np.mean(vals)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = Path(output_dir) / "tables" / "table4_copy_and_repetition.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"Table 4 saved: {out_path}")


def generate_seed_robustness_table(df: pd.DataFrame, output_dir: str):
    """Table 7: seed sensitivity summary."""
    if "seed" not in df.columns:
        return

    metrics = ["ser_at_4", "mmsl", "distinct_4", "loop_free_length"]
    available = [m for m in metrics if m in df.columns]

    rows = []
    for method_id in df["method_id"].unique():
        mdf = df[df["method_id"] == method_id]
        row = {"method_id": method_id}
        for metric in available:
            seed_means = mdf.groupby("seed")[metric].mean()
            row[f"{metric}_seed_std"] = seed_means.std()
            row[f"{metric}_seed_range"] = seed_means.max() - seed_means.min()
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = Path(output_dir) / "tables" / "table7_seed_robustness.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"Table 7 saved: {out_path}")


def generate_pairwise_tests(df: pd.DataFrame, output_dir: str):
    """Run Wilcoxon signed-rank tests for DRY vs each baseline."""
    from scipy.stats import wilcoxon
    from itertools import combinations

    if "dry" not in df["method_id"].values:
        print("No DRY results found, skipping pairwise tests")
        return

    # Get per-prompt means (averaging over seeds)
    per_prompt = df.groupby(["prompt_id", "method_id"]).agg({
        "ser_at_4": "mean",
        "distinct_4": "mean",
        "mmsl": "mean",
        "loop_free_length": "mean",
    }).reset_index()

    dry_data = per_prompt[per_prompt["method_id"] == "dry"]
    baselines = [m for m in per_prompt["method_id"].unique() if m != "dry"]

    rows = []
    for baseline in baselines:
        base_data = per_prompt[per_prompt["method_id"] == baseline]

        # Align on prompt_id
        merged = dry_data.merge(base_data, on="prompt_id", suffixes=("_dry", "_base"))

        for metric in ["ser_at_4", "distinct_4", "mmsl", "loop_free_length"]:
            dry_vals = merged[f"{metric}_dry"].values
            base_vals = merged[f"{metric}_base"].values

            if len(dry_vals) < 3:
                continue

            diff = dry_vals - base_vals
            if np.all(diff == 0):
                continue

            try:
                stat, p = wilcoxon(dry_vals, base_vals, alternative="two-sided")
                effect = compute_effect_size(dry_vals, base_vals)
                rows.append({
                    "comparison": f"dry_vs_{baseline}",
                    "metric": metric,
                    "wilcoxon_stat": stat,
                    "p_value": p,
                    "effect_size_d": effect,
                    "dry_mean": np.mean(dry_vals),
                    "baseline_mean": np.mean(base_vals),
                    "n_pairs": len(dry_vals),
                })
            except ValueError:
                pass

    if rows:
        out_df = pd.DataFrame(rows)
        # Holm correction
        p_vals = out_df["p_value"].values
        n_tests = len(p_vals)
        sorted_idx = np.argsort(p_vals)
        corrected = np.zeros(n_tests)
        for rank, idx in enumerate(sorted_idx):
            corrected[idx] = min(1.0, p_vals[idx] * (n_tests - rank))
        out_df["p_value_holm"] = corrected

        out_path = Path(output_dir) / "stats" / "pairwise_tests.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False, float_format="%.6f")
        print(f"Pairwise tests saved: {out_path}")


# =============================================================================
# Figures
# =============================================================================

METHOD_COLORS = {
    "none": "#999999",
    "repetition_penalty": "#e74c3c",
    "presence_penalty": "#e67e22",
    "frequency_penalty": "#f39c12",
    "no_repeat_ngram": "#9b59b6",
    "dry": "#2ecc71",
    "placebo_intervention_matched": "#3498db",
    "practical_tuned_stack": "#1abc9c",
}

METHOD_LABELS = {
    "none": "No Control",
    "repetition_penalty": "Rep. Penalty",
    "presence_penalty": "Presence Pen.",
    "frequency_penalty": "Frequency Pen.",
    "no_repeat_ngram": "No-Repeat N-gram",
    "dry": "DRY",
    "placebo_intervention_matched": "Placebo",
    "practical_tuned_stack": "Practical Stack",
}


def plot_pareto_frontier(df: pd.DataFrame, output_dir: str):
    """Figure 2: Quality vs Looping Pareto frontier."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for method_id in df["method_id"].unique():
        mdf = df[df["method_id"] == method_id]
        if "method_params_str" in mdf.columns:
            # Average per param config
            grouped = mdf.groupby("method_params_str").agg({
                "ser_at_4": "mean",
                "distinct_4": "mean",
            }).reset_index()
        else:
            grouped = mdf.groupby("method_id").agg({
                "ser_at_4": "mean",
                "distinct_4": "mean",
            }).reset_index()

        color = METHOD_COLORS.get(method_id, "#333333")
        label = METHOD_LABELS.get(method_id, method_id)
        ax.scatter(
            grouped["ser_at_4"], grouped["distinct_4"],
            c=color, label=label, alpha=0.7, s=40, edgecolors="white", linewidth=0.5,
        )

    ax.set_xlabel("SER@4 (lower = fewer loops)", fontsize=12)
    ax.set_ylabel("Distinct-4 (higher = more diverse)", fontsize=12)
    ax.set_title("Quality vs Loop Suppression Frontier", fontsize=14)
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    out_path = Path(output_dir) / "figures" / "fig2_pareto_frontier.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 2 saved: {out_path}")


def plot_loop_free_length_distribution(df: pd.DataFrame, output_dir: str):
    """Figure 3: Distribution of loop-free generation length."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    methods_to_plot = ["none", "repetition_penalty", "no_repeat_ngram", "dry", "practical_tuned_stack"]
    methods_present = [m for m in methods_to_plot if m in df["method_id"].unique()]

    for method_id in methods_present:
        mdf = df[df["method_id"] == method_id]
        vals = mdf["loop_free_length"].dropna().values
        if len(vals) == 0:
            continue
        color = METHOD_COLORS.get(method_id, "#333333")
        label = METHOD_LABELS.get(method_id, method_id)
        ax.hist(vals, bins=30, alpha=0.4, color=color, label=label, density=True)

    ax.set_xlabel("Loop-Free Length (tokens)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Distribution of Loop-Free Generation Length", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    out_path = Path(output_dir) / "figures" / "fig3_loop_free_length.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 3 saved: {out_path}")


def plot_method_comparison_bars(df: pd.DataFrame, output_dir: str):
    """Figure 4: Bar chart comparing methods across key metrics."""
    if not HAS_MPL:
        return

    metrics = ["ser_at_4", "distinct_4", "compression_ratio", "loop_free_length"]
    available = [m for m in metrics if m in df.columns]

    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    method_order = ["none", "repetition_penalty", "presence_penalty", "frequency_penalty",
                     "no_repeat_ngram", "practical_tuned_stack", "placebo_intervention_matched", "dry"]
    methods_present = [m for m in method_order if m in df["method_id"].unique()]

    for ax, metric in zip(axes, available):
        means = []
        errs = []
        colors = []
        labels = []
        for method_id in methods_present:
            mdf = df[df["method_id"] == method_id]
            vals = mdf[metric].dropna().values
            if len(vals) == 0:
                continue
            mean, lo, hi = bootstrap_ci(vals)
            means.append(mean)
            errs.append([mean - lo, hi - mean])
            colors.append(METHOD_COLORS.get(method_id, "#333333"))
            labels.append(METHOD_LABELS.get(method_id, method_id))

        if not means:
            continue

        errs = np.array(errs).T
        x = np.arange(len(means))
        ax.bar(x, means, yerr=errs, color=colors, alpha=0.8, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(metric.replace("_", " ").title(), fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Method Comparison Across Key Metrics", fontsize=14)
    fig.tight_layout()

    out_path = Path(output_dir) / "figures" / "fig4_method_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 4 saved: {out_path}")


def plot_by_model_scale(df: pd.DataFrame, output_dir: str):
    """Figure showing DRY effectiveness across model scales."""
    if not HAS_MPL or "scale_bucket" not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric in zip(axes, ["ser_at_4", "distinct_4"]):
        if metric not in df.columns:
            continue

        for method_id in ["none", "repetition_penalty", "dry", "practical_tuned_stack"]:
            mdf = df[df["method_id"] == method_id]
            if mdf.empty:
                continue

            scale_means = mdf.groupby("scale_bucket")[metric].mean()
            color = METHOD_COLORS.get(method_id, "#333333")
            label = METHOD_LABELS.get(method_id, method_id)
            ax.plot(scale_means.index, scale_means.values, "o-", color=color, label=label, markersize=8)

        ax.set_xlabel("Model Scale", fontsize=12)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Method Effectiveness Across Model Scales", fontsize=14)
    fig.tight_layout()

    out_path = Path(output_dir) / "figures" / "fig_model_scale.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Model scale figure saved: {out_path}")


def plot_by_prompt_family(df: pd.DataFrame, output_dir: str):
    """Heatmap of SER@4 by method and prompt family."""
    if not HAS_MPL or "ser_at_4" not in df.columns:
        return

    pivot = df.pivot_table(values="ser_at_4", index="method_id", columns="prompt_family", aggfunc="mean")
    if pivot.empty:
        return

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    labels = [METHOD_LABELS.get(m, m) for m in pivot.index]
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7,
                       color="white" if val > 0.3 else "black")

    fig.colorbar(im, ax=ax, label="SER@4")
    ax.set_title("SER@4 by Method and Prompt Family", fontsize=14)
    fig.tight_layout()

    out_path = Path(output_dir) / "figures" / "fig_heatmap_ser4.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap saved: {out_path}")


def plot_runtime(df: pd.DataFrame, output_dir: str):
    """Figure 7: Runtime overhead comparison."""
    if not HAS_MPL or "tokens_per_second" not in df.columns:
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    method_order = ["none", "repetition_penalty", "presence_penalty", "frequency_penalty",
                     "no_repeat_ngram", "practical_tuned_stack", "placebo_intervention_matched", "dry"]
    methods_present = [m for m in method_order if m in df["method_id"].unique()]

    means = []
    labels = []
    colors = []
    for method_id in methods_present:
        mdf = df[df["method_id"] == method_id]
        tps = mdf["tokens_per_second"].dropna().values
        if len(tps) == 0:
            continue
        means.append(np.mean(tps))
        labels.append(METHOD_LABELS.get(method_id, method_id))
        colors.append(METHOD_COLORS.get(method_id, "#333333"))

    if not means:
        return

    x = np.arange(len(means))
    ax.bar(x, means, color=colors, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Tokens/Second", fontsize=12)
    ax.set_title("Generation Speed by Method", fontsize=14)
    ax.grid(True, alpha=0.3, axis="y")

    # Add baseline reference line
    if means:
        ax.axhline(y=means[0], color="gray", linestyle="--", alpha=0.5, label="No control baseline")
        ax.legend()

    fig.tight_layout()
    out_path = Path(output_dir) / "figures" / "fig7_runtime.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 7 saved: {out_path}")


def run_full_analysis(artifacts_dir: str = "C:/DRY/artifacts"):
    """Run complete analysis pipeline."""
    print(f"\n{'='*60}")
    print("DRY Paper Analysis Pipeline")
    print(f"{'='*60}\n")

    df = load_results(artifacts_dir)
    print(f"Loaded {len(df)} results")
    print(f"Methods: {df['method_id'].unique().tolist()}")
    print(f"Models: {df['model_id'].unique().tolist()}")
    print(f"Families: {df['prompt_family'].unique().tolist()}")

    # Tables
    generate_summary_table(df, artifacts_dir)
    generate_copy_table(df, artifacts_dir)
    generate_seed_robustness_table(df, artifacts_dir)
    generate_pairwise_tests(df, artifacts_dir)

    # Figures
    plot_pareto_frontier(df, artifacts_dir)
    plot_loop_free_length_distribution(df, artifacts_dir)
    plot_method_comparison_bars(df, artifacts_dir)
    plot_by_model_scale(df, artifacts_dir)
    plot_by_prompt_family(df, artifacts_dir)
    plot_runtime(df, artifacts_dir)

    print(f"\nAnalysis complete!")


if __name__ == "__main__":
    artifacts_dir = sys.argv[1] if len(sys.argv) > 1 else "C:/DRY/artifacts"
    run_full_analysis(artifacts_dir)
