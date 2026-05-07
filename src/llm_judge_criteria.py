"""
Multi-criteria LLM-as-judge evaluation.

Scores each output independently on 7 criteria (1-5 scale).
All criteria are reported — no selective reporting.

Usage:
    uv run python src/llm_judge_criteria.py results_with_text.csv
"""

import sys
import os
import json
import time
import random
import re
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import anthropic
except ImportError:
    os.system(f"{sys.executable} -m pip install anthropic")
    import anthropic


# All 7 criteria — every one is reported in the paper
CRITERIA = [
    "coherence",
    "fluency",
    "relevance",
    "repetition_avoidance",
    "lexical_diversity",
    "structural_preservation",
    "overall_quality",
]

SCORE_SYSTEM = """You are an expert evaluator of AI-generated text. You will score a single output on 7 criteria using a 1-5 scale.

## Criteria

1. **Coherence** (1-5): Does the text flow logically? Are ideas connected? Does it make sense as a whole?
   - 1: Incoherent, contradictory, or nonsensical
   - 3: Mostly coherent with some awkward transitions
   - 5: Perfectly coherent and well-structured

2. **Fluency** (1-5): Is the text grammatically correct and natural-sounding?
   - 1: Broken grammar, unreadable
   - 3: Readable but occasionally awkward
   - 5: Perfectly fluent, natural prose

3. **Relevance** (1-5): Does the output address the prompt appropriately?
   - 1: Completely off-topic or ignores the prompt
   - 3: Partially addresses the prompt
   - 5: Directly and fully addresses the prompt

4. **Repetition avoidance** (1-5): Is the text free from unnecessary verbatim repetition? Note: deliberate repetition (e.g., speaker labels in dialogue, refrains in songs, recurring names) is NOT a flaw.
   - 1: Severe stuck-in-a-loop repetition, same phrases repeated many times
   - 2: Noticeable repetition of sentences or phrases
   - 3: Some minor repeated content
   - 4: Mostly free of unnecessary repetition
   - 5: No unnecessary repetition at all

5. **Lexical diversity** (1-5): Does the text use varied vocabulary and sentence structures?
   - 1: Extremely monotonous, same words/patterns throughout
   - 3: Moderate variety
   - 5: Rich and varied language

6. **Structural preservation** (1-5): If the prompt implies a format (dialogue, list, code, etc.), does the output maintain that format correctly?
   - 1: Format completely broken or lost
   - 3: Format partially maintained
   - 5: Format perfectly maintained (or N/A — score 5 if no specific format was implied)

7. **Overall quality** (1-5): Your holistic assessment of the output.
   - 1: Very poor
   - 3: Acceptable
   - 5: Excellent

## Response format

You MUST respond with EXACTLY this JSON format and nothing else:

{"coherence": X, "fluency": X, "relevance": X, "repetition_avoidance": X, "lexical_diversity": X, "structural_preservation": X, "overall_quality": X}

where each X is an integer from 1 to 5."""

SCORE_USER_TEMPLATE = """## Prompt given to the model
{prompt}

## Model output to evaluate
{output}

Score this output on all 7 criteria (1-5). Respond with JSON only."""


def score_single(client, prompt_text: str, output_text: str,
                 max_retries: int = 2) -> dict:
    """Score a single output on all criteria. Returns dict of scores."""
    output_text = output_text[:3000]  # truncate

    for attempt in range(max_retries + 1):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=256,
                system=SCORE_SYSTEM,
                messages=[{"role": "user", "content": SCORE_USER_TEMPLATE.format(
                    prompt=prompt_text[:1000],
                    output=output_text,
                )}],
            )
            text = response.content[0].text.strip()

            # Extract JSON — handle cases where model wraps in markdown
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                scores = json.loads(json_match.group())
                # Validate
                valid = all(
                    k in scores and isinstance(scores[k], (int, float)) and 1 <= scores[k] <= 5
                    for k in CRITERIA
                )
                if valid:
                    return {k: int(scores[k]) for k in CRITERIA}

            if attempt < max_retries:
                time.sleep(0.5)
                continue

            # Fallback: return None scores
            return {k: None for k in CRITERIA}

        except Exception as e:
            if attempt < max_retries:
                time.sleep(1)
                continue
            return {k: None for k in CRITERIA}


def run_criteria_eval(csv_path: str, n_per_method: int = 80, seed: int = 42):
    """
    Score generations from each method independently on all criteria.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    print(f"Loading results from {csv_path}...", flush=True)
    df = pd.read_csv(csv_path)
    df = df[df["generated_text"].notna() & (df["generated_text"].str.len() > 10)]

    methods_to_eval = [
        "none", "dry", "repetition_penalty", "presence_penalty",
        "frequency_penalty", "no_repeat_ngram", "practical_tuned_stack",
    ]
    df = df[df["method_id"].isin(methods_to_eval)]

    # Sample n_per_method per method, balanced across models
    rng = random.Random(seed)
    sampled = []
    for method in methods_to_eval:
        method_df = df[df["method_id"] == method]
        n = min(n_per_method, len(method_df))
        if n > 0:
            sampled.append(method_df.sample(n=n, random_state=seed))
    sampled_df = pd.concat(sampled)

    total = len(sampled_df)
    print(f"Scoring {total} outputs across {len(methods_to_eval)} methods...", flush=True)

    results = []
    # Resolve actual prompt text by prompt_id (fixes reviewer critique:
    # judge previously saw only "stress_dialogue_000" for the Prompt field).
    from prompts import generate_all_prompts
    prompt_text_by_id = {p["id"]: p["text"] for p in generate_all_prompts()}

    for i, (_, row) in enumerate(sampled_df.iterrows()):
        pid = row.get("prompt_id", "")
        prompt_text = prompt_text_by_id.get(pid, pid)  # fallback to id if missing
        scores = score_single(
            client,
            prompt_text,
            row["generated_text"],
        )

        results.append({
            "prompt_id": row.get("prompt_id"),
            "prompt_family": row.get("prompt_family"),
            "model_id": row.get("model_id"),
            "method_id": row["method_id"],
            "seed": row.get("seed"),
            **scores,
        })

        if (i + 1) % 20 == 0:
            # Print running averages
            rdf = pd.DataFrame(results)
            dry_avg = rdf[rdf["method_id"] == "dry"][CRITERIA].mean()
            none_avg = rdf[rdf["method_id"] == "none"][CRITERIA].mean()
            print(f"  [{i+1}/{total}]  DRY rep_avoid={dry_avg.get('repetition_avoidance', 0):.2f}  "
                  f"baseline rep_avoid={none_avg.get('repetition_avoidance', 0):.2f}", flush=True)

        time.sleep(0.15)  # rate limit

    results_df = pd.DataFrame(results)

    # Save raw
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(csv_path).parent
    raw_path = out_dir / f"criteria_judge_raw_{timestamp}.csv"
    results_df.to_csv(raw_path, index=False)
    print(f"\nRaw scores: {raw_path}", flush=True)

    # Aggregate: mean score per method per criterion
    print("\n" + "=" * 80, flush=True)
    print("MULTI-CRITERIA EVALUATION (all criteria reported)", flush=True)
    print("=" * 80, flush=True)

    agg = results_df.groupby("method_id")[CRITERIA].mean().round(2)
    agg = agg.reindex(methods_to_eval)
    print(agg.to_string(), flush=True)

    # Save summary
    summary_path = out_dir / f"criteria_judge_summary_{timestamp}.csv"
    agg.to_csv(summary_path)
    print(f"\nSummary: {summary_path}", flush=True)

    # Also print the delta vs baseline
    print("\n--- Delta vs. no-intervention baseline ---", flush=True)
    if "none" in agg.index:
        baseline = agg.loc["none"]
        for method in agg.index:
            if method != "none":
                delta = agg.loc[method] - baseline
                print(f"  {method:28s}: " + "  ".join(
                    f"{c[:8]}={delta[c]:+.2f}" for c in CRITERIA
                ), flush=True)

    return results_df, agg


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results_with_text.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    run_criteria_eval(csv_path, n_per_method=n)


if __name__ == "__main__":
    main()
