"""Compute MAUVE against a *human* reference distribution (WikiText-103),
not the uncontrolled baseline.

This is the standard MAUVE setup from Pillutla et al. (2021): one fixed
human-text reference distribution, and every method (including the
uncontrolled baseline) gets a MAUVE score relative to it.

Mac workaround: MAUVE's built-in featurization hangs in joblib on Darwin,
and FAISS k-means hangs unless OMP threads are pinned to 1. We featurize
texts ourselves on MPS, then pass features into mauve.compute_mauve.

Usage:
    .venv/bin/python3 src/compute_mauve_vs_human.py \
        --gen artifacts/metrics/results_main_with_text.csv \
        --ref artifacts/wikitext103_reference.jsonl \
        --out artifacts/metrics/mauve_vs_human.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("DISABLE_TQDM", "1")

import torch
from transformers import AutoModel, AutoTokenizer

import faiss
faiss.omp_set_num_threads(1)
import mauve  # noqa: E402  (after env vars)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def featurize(texts: list[str], model, tokenizer, device: str,
              max_length: int = 256, batch_size: int = 32) -> np.ndarray:
    """Return last-token hidden state of GPT-2 for each text."""
    feats = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1]
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        last_idx = last_idx.clamp(min=0)
        rng = torch.arange(hidden.size(0), device=hidden.device)
        h = hidden[rng, last_idx]
        feats.append(h.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def load_reference(path: Path) -> list[str]:
    refs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r.get("text", "").strip()
            if len(t) >= 50:
                refs.append(t)
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="CSV with generated_text + model_id + method_id")
    ap.add_argument("--ref", required=True, help="JSONL with `text` records (human reference)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--max-samples", type=int, default=400,
                    help="Cap per (model, method) cell")
    ap.add_argument("--max-length", type=int, default=256,
                    help="Token-truncation length for featurization (MAUVE default 1024).")
    ap.add_argument("--featurize-model", default="gpt2",
                    help="HF model used for features. MAUVE paper used gpt2-large; gpt2 is faster and still standard.")
    ap.add_argument("--num-buckets", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = pick_device()
    print(f"device: {device}", flush=True)
    print(f"loading featurizer: {args.featurize_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.featurize_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(args.featurize_model).to(device).eval()

    print(f"loading reference: {args.ref}", flush=True)
    refs_all = load_reference(Path(args.ref))
    print(f"  {len(refs_all)} reference passages", flush=True)

    rng = np.random.RandomState(args.seed)
    n_ref = min(args.max_samples, len(refs_all))
    ref_idx = rng.choice(len(refs_all), n_ref, replace=False)
    refs = [refs_all[i] for i in ref_idx]
    print(f"  using {len(refs)} reference passages", flush=True)
    print("featurizing reference...", flush=True)
    ref_feats = featurize(refs, model, tokenizer, device, args.max_length)
    print(f"  ref_feats: {ref_feats.shape}", flush=True)

    print(f"loading generations: {args.gen}", flush=True)
    df = pd.read_csv(args.gen)
    df = df[df["generated_text"].notna() & (df["generated_text"].str.len() >= 50)].copy()
    print(f"  {len(df)} non-empty generations", flush=True)

    num_buckets = args.num_buckets
    if num_buckets != "auto":
        num_buckets = int(num_buckets)

    cell_sizes = df.groupby(["model_id", "method_id"]).size()
    n_per_cell = min(int(cell_sizes.min()), args.max_samples, len(ref_feats))
    print(f"\nUsing n={n_per_cell} per cell (min cell={cell_sizes.min()}, "
          f"max_samples={args.max_samples}, n_ref={len(ref_feats)})", flush=True)

    ref_feats = ref_feats[:n_per_cell]

    results = []
    for model_id, method_id in sorted(df.groupby(["model_id", "method_id"]).groups):
        cell = df[(df["model_id"] == model_id) & (df["method_id"] == method_id)]
        texts = cell["generated_text"].tolist()
        if len(texts) < n_per_cell:
            print(f"  SKIP {model_id}/{method_id}: only {len(texts)} (need {n_per_cell})", flush=True)
            continue
        idx = rng.choice(len(texts), n_per_cell, replace=False)
        texts = [texts[i] for i in idx]
        print(f"\n{model_id} / {method_id}: featurizing {len(texts)} texts", flush=True)
        gen_feats = featurize(texts, model, tokenizer, device, args.max_length)

        n = min(len(ref_feats), len(gen_feats))
        print(f"  computing MAUVE (n={n})...", flush=True)
        try:
            out = mauve.compute_mauve(
                p_features=ref_feats[:n],
                q_features=gen_feats[:n],
                num_buckets=num_buckets,
                verbose=False,
                seed=args.seed,
            )
            score = float(out.mauve)
        except Exception as e:
            print(f"    ERROR: {e}", flush=True)
            score = None
        results.append({
            "model_id": model_id,
            "method_id": method_id,
            "mauve_vs_human": score,
            "n_reference": n,
            "n_generated": n,
            "reference_dataset": "wikitext-103",
            "featurize_model": args.featurize_model,
            "max_text_length": args.max_length,
        })
        print(f"    MAUVE = {score}", flush=True)

    out_df = pd.DataFrame(results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}", flush=True)

    pivot = out_df.pivot_table(values="mauve_vs_human", index="method_id",
                               columns="model_id", aggfunc="first")
    print("\nMAUVE vs WikiText-103 (higher = more human-like)")
    print(pivot.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
