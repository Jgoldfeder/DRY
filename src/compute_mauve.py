"""
Compute MAUVE scores from existing generation results.

MAUVE (Pillutla et al., 2021) measures distributional similarity between
model-generated and human-reference text using divergence frontiers.
We use the baseline (no intervention) as the reference distribution
and compute MAUVE for each method.

Usage:
    uv run python src/compute_mauve.py results_mia_full_metrics.csv
    uv run python src/compute_mauve.py artifacts/metrics/metrics_*.csv
"""

import sys
import os
import json
import pandas as pd
import numpy as np
from pathlib import Path

try:
    import mauve
except ImportError:
    print("Installing mauve-text...")
    os.system(f"{sys.executable} -m pip install mauve-text")
    import mauve


def load_results(csv_path: str) -> pd.DataFrame:
    """Load results CSV, extracting generated_text from raw JSONL if needed."""
    df = pd.read_csv(csv_path)

    # If generated_text not in CSV, try to load from JSONL
    if "generated_text" not in df.columns:
        # Try to find matching JSONL
        csv_p = Path(csv_path)
        jsonl_candidates = list(csv_p.parent.glob("*.jsonl")) + \
                           list((csv_p.parent.parent / "raw").glob("*.jsonl"))
        if jsonl_candidates:
            print(f"Loading text from {jsonl_candidates[0]}...")
            records = []
            with open(jsonl_candidates[0]) as f:
                for line in f:
                    records.append(json.loads(line))
            text_df = pd.DataFrame(records)
            if "generated_text" in text_df.columns:
                # Merge on key columns
                merge_cols = ["prompt_id", "model_id", "method_id", "seed"]
                available = [c for c in merge_cols if c in df.columns and c in text_df.columns]
                df = df.merge(
                    text_df[available + ["generated_text"]],
                    on=available, how="left"
                )

    return df


def compute_mauve_scores(df: pd.DataFrame, max_samples: int = 500) -> pd.DataFrame:
    """
    Compute MAUVE for each (method, model) pair using baseline as reference.
    """
    if "generated_text" not in df.columns:
        raise ValueError("No generated_text column found. Need raw JSONL files.")

    # Filter to valid rows
    df = df[df["generated_text"].notna() & (df["generated_text"].str.len() > 10)].copy()

    results = []
    models = df["model_id"].unique()

    for model_id in models:
        model_df = df[df["model_id"] == model_id]

        # Reference: baseline (no intervention) texts
        ref_texts = model_df[model_df["method_id"] == "none"]["generated_text"].tolist()
        if not ref_texts:
            print(f"  No baseline texts for {model_id}, skipping")
            continue

        # Cap reference size
        if len(ref_texts) > max_samples:
            rng = np.random.RandomState(42)
            ref_texts = list(rng.choice(ref_texts, max_samples, replace=False))

        methods = [m for m in model_df["method_id"].unique() if m != "none"]

        for method_id in methods:
            method_texts = model_df[model_df["method_id"] == method_id]["generated_text"].tolist()
            if not method_texts:
                continue

            # Cap
            if len(method_texts) > max_samples:
                rng = np.random.RandomState(42)
                method_texts = list(rng.choice(method_texts, max_samples, replace=False))

            # Need at least some texts
            n = min(len(ref_texts), len(method_texts))
            if n < 10:
                print(f"  Too few texts for {model_id}/{method_id} ({n}), skipping")
                continue

            print(f"  Computing MAUVE: {model_id} / {method_id} "
                  f"(n_ref={len(ref_texts)}, n_gen={len(method_texts)})...")

            try:
                out = mauve.compute_mauve(
                    p_text=ref_texts[:n],
                    q_text=method_texts[:n],
                    device_id=0 if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else -1,
                    max_text_length=512,
                    verbose=False,
                    featurize_model_name="gpt2",
                )
                score = out.mauve
            except Exception as e:
                print(f"    Error: {e}")
                score = None

            results.append({
                "model_id": model_id,
                "method_id": method_id,
                "mauve_score": score,
                "n_reference": len(ref_texts[:n]),
                "n_generated": len(method_texts[:n]),
            })
            if score is not None:
                print(f"    MAUVE = {score:.4f}")

    return pd.DataFrame(results)


def main():
    if len(sys.argv) < 2:
        # Try to find results automatically
        candidates = list(Path(".").glob("results_*_metrics.csv")) + \
                     list(Path("artifacts/metrics").glob("metrics_*.csv"))
        if not candidates:
            print("Usage: python compute_mauve.py <results_csv> [<jsonl_dir>]")
            sys.exit(1)
        csv_path = str(candidates[0])
        print(f"Auto-detected: {csv_path}")
    else:
        csv_path = sys.argv[1]

    print(f"Loading results from {csv_path}...")
    df = load_results(csv_path)
    print(f"  {len(df)} rows, {df['method_id'].nunique()} methods, "
          f"{df['model_id'].nunique()} models")

    if "generated_text" not in df.columns:
        print("\nERROR: No generated_text found. Need JSONL files alongside CSV.")
        print("Looking for JSONL files...")
        # Try loading all JSONL
        for jsonl in Path(".").rglob("*.jsonl"):
            print(f"  Found: {jsonl}")
        sys.exit(1)

    scores_df = compute_mauve_scores(df)

    # Save
    out_path = Path(csv_path).parent / "mauve_scores.csv"
    scores_df.to_csv(out_path, index=False)
    print(f"\nMAUVE scores saved to {out_path}")

    # Print summary table
    if not scores_df.empty:
        print("\n" + "="*60)
        print("MAUVE Score Summary (higher = more similar to baseline)")
        print("="*60)
        pivot = scores_df.pivot_table(
            values="mauve_score", index="method_id", columns="model_id",
            aggfunc="first"
        )
        print(pivot.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
