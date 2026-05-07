"""Multi-judge calibration for LLM-as-judge reviewer weakness.

Reads existing Sonnet-4 judge results (`criteria_judge_raw_*.csv`) and re-judges
a subset with Haiku 4.5 on the SAME (prompt_id, method_id, seed) items. Saves
results to a new CSV so Spearman / Krippendorff agreement can be computed
downstream.

Also fixes the reviewer-critique bug where the original judge saw prompt_id
("stress_dialogue_000") instead of the actual prompt text.

Usage:
    .venv/bin/python3 src/llm_judge_calibration.py [--n 200] [--model haiku]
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

MODEL_ALIASES = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-7",
    "sonnet4": "claude-sonnet-4-20250514",
}

SCORE_SYSTEM = """You are an expert evaluator of AI-generated text. You will score a single output on 7 criteria using a 1-5 scale.

## Criteria

1. **Coherence** (1-5): Does the text flow logically? Are ideas connected? Does it make sense as a whole?
2. **Fluency** (1-5): Is the text grammatically correct and natural-sounding?
3. **Relevance** (1-5): Does the output address the prompt appropriately?
4. **Repetition avoidance** (1-5): Is the text free from unnecessary verbatim repetition? Deliberate repetition (speaker labels, refrains, recurring names) is NOT a flaw.
5. **Lexical diversity** (1-5): Does the text use varied vocabulary and sentence structures?
6. **Structural preservation** (1-5): If the prompt implies a format, is it preserved? Score 5 if no format implied.
7. **Overall quality** (1-5): Holistic assessment.

## Response format

Respond with EXACTLY this JSON format and nothing else:

{"coherence": X, "fluency": X, "relevance": X, "repetition_avoidance": X, "lexical_diversity": X, "structural_preservation": X, "overall_quality": X}"""

SCORE_USER_TEMPLATE = """## Prompt given to the model
{prompt}

## Model output to evaluate
{output}

Score this output on all 7 criteria (1-5). Respond with JSON only."""


def score_one(client, model_id: str, prompt_text: str, output_text: str,
              max_retries: int = 2) -> dict:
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
                valid = all(k in scores and isinstance(scores[k], (int, float))
                            and 1 <= scores[k] <= 5 for k in CRITERIA)
                if valid:
                    return {k: int(scores[k]) for k in CRITERIA}
            if attempt < max_retries:
                time.sleep(0.5); continue
            return {k: None for k in CRITERIA}
        except Exception as e:
            print(f"  API error: {e}", flush=True)
            if attempt < max_retries:
                time.sleep(1); continue
            return {k: None for k in CRITERIA}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="samples per judge")
    ap.add_argument("--model", default="haiku", choices=list(MODEL_ALIASES))
    ap.add_argument("--ref-csv", default=str(ROOT / "criteria_judge_raw_20260405_004855.csv"))
    ap.add_argument("--text-csv", default=str(ROOT / "results_with_text.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: set ANTHROPIC_API_KEY", flush=True); sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)
    model_id = MODEL_ALIASES[args.model]
    print(f"Calibrating judge: {model_id}", flush=True)

    ref = pd.read_csv(args.ref_csv)
    text = pd.read_csv(args.text_csv)
    text = text[text["generated_text"].notna() & (text["generated_text"].str.len() > 10)]

    prompt_text_by_id = {p["id"]: p["text"] for p in generate_all_prompts()}

    key = ["prompt_id", "model_id", "method_id", "seed"]
    merged = ref.merge(text[key + ["generated_text"]], on=key, how="inner")
    merged = merged.drop_duplicates(subset=key, keep="first")

    sample = merged.sample(n=min(args.n, len(merged)), random_state=args.seed).reset_index(drop=True)
    print(f"Scoring {len(sample)} items already judged by Sonnet 4 with {model_id}...", flush=True)

    out_rows = []
    for i, row in sample.iterrows():
        pid = row["prompt_id"]
        prompt_text = prompt_text_by_id.get(pid, pid)  # fallback to id if missing
        scores = score_one(client, model_id, prompt_text, row["generated_text"])
        out_rows.append({
            "prompt_id": pid, "prompt_family": row.get("prompt_family"),
            "model_id": row.get("model_id"), "method_id": row["method_id"],
            "seed": row["seed"], "judge_model": args.model,
            **scores,
        })
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(sample)}] latest scores: {scores}", flush=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = ROOT / f"criteria_judge_calibration_{args.model}_{ts}.csv"
    pd.DataFrame(out_rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}", flush=True)

    cal = pd.DataFrame(out_rows)
    cal_key = cal.set_index(key)[CRITERIA]
    ref_key = ref.drop_duplicates(subset=key, keep="first").set_index(key)[CRITERIA]
    shared = cal_key.index.intersection(ref_key.index)
    if len(shared) > 10:
        print(f"\nSpearman agreement with Sonnet 4 on {len(shared)} shared items:", flush=True)
        for c in CRITERIA:
            a = cal_key.loc[shared, c].astype(float)
            b = ref_key.loc[shared, c].astype(float)
            mask = a.notna() & b.notna()
            if mask.sum() > 5:
                r = a[mask].corr(b[mask], method="spearman")
                print(f"  {c:<25} rho={r:.3f}  (n={int(mask.sum())})", flush=True)


if __name__ == "__main__":
    main()
