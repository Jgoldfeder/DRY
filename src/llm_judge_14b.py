"""LLM-as-judge on 14B generations.

Consolidates 14B text data from all raw jsonl sources, samples 80 per method,
scores with Claude Sonnet 4 using the corrected prompt-text-visible protocol.
Extends Table 5's quality evaluation to the 14B scale.
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

try:
    import anthropic
except ImportError:
    os.system(f"{sys.executable} -m pip install anthropic")
    import anthropic

from prompts import generate_all_prompts

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = [
    "coherence", "fluency", "relevance", "repetition_avoidance",
    "lexical_diversity", "structural_preservation", "overall_quality",
]

SCORE_SYSTEM = """You are an expert evaluator of AI-generated text. You will score a single output on 7 criteria using a 1-5 scale.

## Criteria

1. **Coherence** (1-5): Does the text flow logically? Are ideas connected?
2. **Fluency** (1-5): Grammar, naturalness.
3. **Relevance** (1-5): Does the output address the prompt?
4. **Repetition avoidance** (1-5): Free from unnecessary verbatim repetition. Deliberate repetition (speaker labels, refrains) is NOT a flaw.
5. **Lexical diversity** (1-5): Varied vocabulary and sentence structures.
6. **Structural preservation** (1-5): Is the implied format preserved? (Score 5 if no format implied.)
7. **Overall quality** (1-5): Holistic assessment.

Respond with EXACTLY this JSON format and nothing else:

{"coherence": X, "fluency": X, "relevance": X, "repetition_avoidance": X, "lexical_diversity": X, "structural_preservation": X, "overall_quality": X}"""

SCORE_USER_TEMPLATE = """## Prompt given to the model
{prompt}

## Model output to evaluate
{output}

Score this output on all 7 criteria (1-5). Respond with JSON only."""


def score_one(client, model_id, prompt_text, output_text, max_retries=2):
    output_text = output_text[:3000]
    prompt_text = prompt_text[:2000]
    for attempt in range(max_retries + 1):
        try:
            resp = client.messages.create(
                model=model_id, max_tokens=256, system=SCORE_SYSTEM,
                messages=[{"role": "user", "content": SCORE_USER_TEMPLATE.format(
                    prompt=prompt_text, output=output_text)}],
            )
            if not resp.content:
                if attempt < max_retries:
                    time.sleep(0.5); continue
                return {k: None for k in CRITERIA}
            text = resp.content[0].text.strip()
            m = re.search(r"\{[^}]+\}", text)
            if m:
                scores = json.loads(m.group())
                if all(k in scores and isinstance(scores[k], (int, float))
                       and 1 <= scores[k] <= 5 for k in CRITERIA):
                    return {k: int(scores[k]) for k in CRITERIA}
            if attempt < max_retries:
                time.sleep(0.5); continue
            return {k: None for k in CRITERIA}
        except Exception as e:
            print(f"  API error: {e}", flush=True)
            if attempt < max_retries:
                time.sleep(1); continue
            return {k: None for k in CRITERIA}


def load_14b_texts():
    """Collect 14B generated_text from all jsonl sources (regime_a only)."""
    rows = []
    for p in sorted((ROOT / "artifacts" / "raw").glob("*.jsonl")):
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if (r.get("model_id") == "qwen2.5-14b"
                        and r.get("regime_id", "regime_a") == "regime_a"
                        and r.get("generated_text")
                        and len(r["generated_text"]) > 10):
                        rows.append({
                            "prompt_id": r["prompt_id"],
                            "prompt_family": r.get("prompt_family"),
                            "method_id": r["method_id"],
                            "seed": r["seed"],
                            "generated_text": r["generated_text"],
                        })
        except Exception as e:
            print(f"Skip {p.name}: {e}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["prompt_id", "method_id", "seed"], keep="first")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-method", type=int, default=80)
    ap.add_argument("--model", default="claude-sonnet-4-20250514")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: set ANTHROPIC_API_KEY", flush=True); sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)

    print(f"Loading 14B text data...", flush=True)
    df = load_14b_texts()
    print(f"Found {len(df)} 14B generations across methods: {sorted(df.method_id.unique())}", flush=True)

    prompt_text_by_id = {p["id"]: p["text"] for p in generate_all_prompts()}

    methods = ["none", "dry", "repetition_penalty", "presence_penalty",
               "frequency_penalty", "no_repeat_ngram"]
    sampled = []
    import random
    rng = random.Random(args.seed)
    for m in methods:
        sub = df[df["method_id"] == m]
        n = min(args.n_per_method, len(sub))
        if n > 0:
            sampled.append(sub.sample(n=n, random_state=args.seed))
    samp = pd.concat(sampled) if sampled else pd.DataFrame()
    print(f"Scoring {len(samp)} 14B outputs with {args.model}...", flush=True)

    out_rows = []
    for i, row in samp.reset_index(drop=True).iterrows():
        pid = row["prompt_id"]
        prompt_text = prompt_text_by_id.get(pid, pid)
        scores = score_one(client, args.model, prompt_text, row["generated_text"])
        out_rows.append({
            "prompt_id": pid, "prompt_family": row.get("prompt_family"),
            "model_id": "qwen2.5-14b", "method_id": row["method_id"],
            "seed": row["seed"], "judge_model": args.model,
            **scores,
        })
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(samp)}] latest scores: {scores}", flush=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = ROOT / f"criteria_judge_14b_{ts}.csv"
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}", flush=True)

    print("\nPer-method 14B mean scores:", flush=True)
    print(out_df.groupby("method_id")[CRITERIA].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
