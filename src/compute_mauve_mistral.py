"""Compute MAUVE for Mistral-7B (cross-family extension).

Loads all Mistral raw jsonls on lain, combines into one corpus per method,
computes MAUVE vs. baseline reference. Fills the gap left by the main MAUVE
run, which only covered the three primary models (Qwen 1.5B/7B, Llama 3B).
"""
import sys, os, json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import mauve
except ImportError:
    os.system(f"{sys.executable} -m pip install mauve-text")
    import mauve

if sys.platform == "win32":
    root = Path("C:/Users/" + os.environ.get("USERNAME", "user") + "/DRY")
else:
    root = Path.home() / "DRY"

raw_dir = root / "artifacts" / "raw"
candidates = sorted(raw_dir.glob("results_mistral*.jsonl"))
print(f"Loading {len(candidates)} Mistral raw files:")
for p in candidates:
    print(f"  {p.name}")

rows = []
for p in candidates:
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("generated_text") and len(r["generated_text"]) > 10:
                    rows.append({
                        "method_id": r["method_id"],
                        "regime_id": r.get("regime_id", "regime_a"),
                        "seed": r["seed"],
                        "prompt_id": r["prompt_id"],
                        "generated_text": r["generated_text"],
                    })
    except Exception as e:
        print(f"  SKIP {p.name}: {e}")

df = pd.DataFrame(rows).drop_duplicates(["method_id","regime_id","seed","prompt_id"])
print(f"\nTotal unique rows: {len(df)}")
print(df.groupby(["regime_id","method_id"]).size().unstack(fill_value=0))

results = []
for regime in sorted(df["regime_id"].unique()):
    sub = df[df["regime_id"] == regime]
    ref = sub[sub["method_id"] == "none"]["generated_text"].tolist()
    if not ref:
        print(f"No reference for {regime}")
        continue
    max_samples = 400
    rng = np.random.RandomState(42)
    if len(ref) > max_samples:
        ref = list(rng.choice(ref, max_samples, replace=False))
    print(f"\n=== {regime} ===  n_ref={len(ref)}")
    for method in sorted(sub["method_id"].unique()):
        if method == "none":
            continue
        texts = sub[sub["method_id"] == method]["generated_text"].tolist()
        if len(texts) > max_samples:
            texts = list(rng.choice(texts, max_samples, replace=False))
        n = min(len(ref), len(texts))
        if n < 50:
            print(f"  SKIP {method}: n={n}")
            continue
        print(f"  {method}: computing MAUVE with n={n}...", flush=True)
        try:
            out = mauve.compute_mauve(
                p_text=ref[:n], q_text=texts[:n],
                device_id=0, max_text_length=512, verbose=False,
                featurize_model_name="gpt2",
            )
            score = out.mauve
        except Exception as e:
            print(f"    FAIL: {e}")
            score = None
        results.append({"regime": regime, "method": method,
                        "mauve": score, "n_ref": n, "n_gen": n})
        if score is not None:
            print(f"    MAUVE = {score:.4f}", flush=True)

df_out = pd.DataFrame(results)
out_path = root / "artifacts" / "metrics" / "mauve_mistral.csv"
df_out.to_csv(out_path, index=False)
print(f"\nSaved {out_path}")
print(df_out.to_string(index=False))
