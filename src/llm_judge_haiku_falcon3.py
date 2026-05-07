"""Re-judge the same 480 Mistral-7B outputs Sonnet 4 already judged, with Haiku 4.5,
to compute Spearman cross-judge agreement at the cross-family extension.

Mirrors the existing Sonnet-vs-Haiku validation done at the 14B scale (paper
section app:14b paragraph "14B perceived quality") but for the Mistral family.
Closes the implicit gap that Mistral has only single-judge coverage.
"""
import os, sys, json, time, re
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import anthropic
except ImportError:
    os.system(f"{sys.executable} -m pip install anthropic")
    import anthropic

CRITERIA = ["coherence","fluency","relevance","repetition_avoidance",
            "lexical_diversity","structural_preservation","overall_quality"]

JUDGE_MODEL = "claude-haiku-4-5"

SCORE_SYSTEM = """You are an expert evaluator of AI-generated text. You will score a single output on 7 criteria using a 1-5 scale.

## Criteria

1. **Coherence** (1-5): Does the text flow logically? Are ideas connected? Does it make sense as a whole?
   - 1: Incoherent, contradictory, or nonsensical
   - 3: Mostly coherent with some awkward transitions
   - 5: Perfectly coherent and well-structured

2. **Fluency** (1-5): Is the text grammatically correct and natural-sounding?
   - 1: Broken grammar, unreadable
   - 3: Mostly fluent with occasional errors
   - 5: Perfectly fluent, native-quality prose

3. **Relevance** (1-5): How well does the output address the prompt?
   - 1: Off-topic or ignores the prompt
   - 3: Partially addresses the prompt
   - 5: Directly and fully addresses the prompt

4. **Repetition_Avoidance** (1-5): Does the text avoid getting stuck in loops?
   - 1: Severe verbatim repetition (long loops)
   - 3: Some local repetition or near-repetition
   - 5: No problematic repetition

5. **Lexical_Diversity** (1-5): Does the text use varied vocabulary?
   - 1: Very limited vocabulary, monotonous
   - 3: Average vocabulary range
   - 5: Rich, varied vocabulary

6. **Structural_Preservation** (1-5): Does the text appropriately use structural elements (lists, dialogue tags, formatting) when called for?
   - 1: Structure broken or absent when needed
   - 3: Structure mostly preserved
   - 5: Structure perfectly maintained

7. **Overall_Quality** (1-5): Overall, how well does the output serve its purpose?
   - 1: Unusable
   - 3: Acceptable
   - 5: Excellent

Output ONLY a JSON object with these 7 keys (lowercase) and integer values 1-5. No prose, no markdown."""


def score_single(client, prompt_text, generated_text, max_retries=3):
    user = f"## Prompt\n{prompt_text}\n\n## Generated output\n{generated_text}\n\n## Scores"
    for attempt in range(max_retries + 1):
        try:
            resp = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=200,
                system=SCORE_SYSTEM,
                messages=[{"role": "user", "content": user}],
            )
            text = resp.content[0].text
            m = re.search(r"\{[^}]+\}", text, re.DOTALL)
            if m:
                scores = json.loads(m.group(0))
                if all(k in scores and isinstance(scores[k], (int, float)) and 1 <= scores[k] <= 5 for k in CRITERIA):
                    return {k: int(scores[k]) for k in CRITERIA}
            if attempt < max_retries:
                time.sleep(0.5); continue
            return {k: None for k in CRITERIA}
        except Exception:
            if attempt < max_retries:
                time.sleep(1); continue
            return {k: None for k in CRITERIA}


def main():
    sonnet_path = "criteria_judge_falcon3_sonnet_20260417_162302.csv"
    text_path = "falcon3_all_with_text.csv"
    print(f"Loading Sonnet keys from {sonnet_path}", flush=True)
    sonnet = pd.read_csv(sonnet_path)
    print(f"  Sonnet rows: {len(sonnet)}", flush=True)
    print(f"Loading text from {text_path}", flush=True)
    text = pd.read_csv(text_path)
    text = text.rename(columns={c: c for c in text.columns})
    keys = ["prompt_id","model_id","method_id","seed"]

    # Load prompt text dict
    sys.path.insert(0, "src")
    from prompts import generate_all_prompts
    prompt_text_by_id = {p["id"]: p["text"] for p in generate_all_prompts()}

    # Join Sonnet keys with text
    merged = sonnet[keys].merge(text[keys + ["generated_text"]], on=keys, how="left")
    missing = merged["generated_text"].isna().sum()
    print(f"  Missing text for {missing}/{len(merged)} keys", flush=True)
    merged = merged.dropna(subset=["generated_text"])
    merged = merged[merged["generated_text"].str.len() > 10]
    print(f"  To judge: {len(merged)}", flush=True)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set"); sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)

    results = []
    for i, row in merged.reset_index(drop=True).iterrows():
        pid = row["prompt_id"]
        prompt_text = prompt_text_by_id.get(pid, pid)
        scores = score_single(client, prompt_text, row["generated_text"])
        results.append({
            "prompt_id": pid, "model_id": row["model_id"],
            "method_id": row["method_id"], "seed": row["seed"],
            **scores,
        })
        if (i+1) % 40 == 0:
            done = pd.DataFrame(results)
            dry = done[done.method_id=="dry"][CRITERIA].mean()
            non = done[done.method_id=="none"][CRITERIA].mean()
            print(f"  [{i+1}/{len(merged)}] DRY rep_avoid={dry.get('repetition_avoidance',0):.2f} "
                  f"none rep_avoid={non.get('repetition_avoidance',0):.2f}", flush=True)
        time.sleep(0.1)

    df_h = pd.DataFrame(results)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(f"criteria_judge_haiku_falcon3_{ts}.csv")
    df_h.to_csv(out, index=False)
    print(f"\nSaved {out}", flush=True)

    # Compute Spearman vs Sonnet on the same keys
    sonnet_keyed = sonnet.set_index(keys)
    haiku_keyed = df_h.set_index(keys)
    common_idx = sonnet_keyed.index.intersection(haiku_keyed.index)
    print(f"Common keys for Spearman: {len(common_idx)}", flush=True)
    from scipy.stats import spearmanr
    print("\nSonnet vs. Haiku Spearman per criterion:")
    for c in CRITERIA:
        s = sonnet_keyed.loc[common_idx, c].astype(float).values
        h = haiku_keyed.loc[common_idx, c].astype(float).values
        mask = ~(np.isnan(s) | np.isnan(h))
        rho, p = spearmanr(s[mask], h[mask])
        print(f"  {c:25s} rho={rho:.3f}  p={p:.2e}  n={mask.sum()}")

    out_spear = Path(f"artifacts/metrics/interjudge_falcon3_spearman_{ts}.csv")
    out_spear.parent.mkdir(parents=True, exist_ok=True)
    spearman_rows = []
    for c in CRITERIA:
        s = sonnet_keyed.loc[common_idx, c].astype(float).values
        h = haiku_keyed.loc[common_idx, c].astype(float).values
        mask = ~(np.isnan(s) | np.isnan(h))
        rho, p = spearmanr(s[mask], h[mask])
        spearman_rows.append({"criterion": c, "spearman_rho": rho, "p_value": p, "n": int(mask.sum())})
    pd.DataFrame(spearman_rows).to_csv(out_spear, index=False)
    print(f"Saved Spearman summary to {out_spear}")


if __name__ == "__main__":
    main()
