"""Sonnet 4 LLM-judge on Falcon3-7B DRY vs none outputs.
Initial 2-method judge for the Falcon3 cross-family probe.
Will be extended to 6 methods once Falcon3 baselines complete.
"""
import os, sys, json, time, re
import pandas as pd
from pathlib import Path
from datetime import datetime
try:
    import anthropic
except ImportError:
    os.system(f"{sys.executable} -m pip install anthropic")
    import anthropic

CRITERIA = ["coherence","fluency","relevance","repetition_avoidance",
            "lexical_diversity","structural_preservation","overall_quality"]
JUDGE_MODEL = "claude-sonnet-4-6"

SCORE_SYSTEM = """You are an expert evaluator of AI-generated text. You will score a single output on 7 criteria using a 1-5 scale.

## Criteria

1. **Coherence** (1-5): Does the text flow logically? Are ideas connected? Does it make sense as a whole?
2. **Fluency** (1-5): Is the text grammatically correct and natural-sounding?
3. **Relevance** (1-5): How well does the output address the prompt?
4. **Repetition_Avoidance** (1-5): Does the text avoid getting stuck in loops?
5. **Lexical_Diversity** (1-5): Does the text use varied vocabulary?
6. **Structural_Preservation** (1-5): Does the text appropriately use structural elements when called for?
7. **Overall_Quality** (1-5): Overall, how well does the output serve its purpose?

Output ONLY a JSON object with these 7 keys (lowercase) and integer values 1-5. No prose, no markdown."""

def score_single(client, prompt_text, generated_text, max_retries=3):
    user = f"## Prompt\n{prompt_text}\n\n## Generated output\n{generated_text}\n\n## Scores"
    for attempt in range(max_retries+1):
        try:
            resp = client.messages.create(
                model=JUDGE_MODEL, max_tokens=200,
                system=SCORE_SYSTEM,
                messages=[{"role":"user","content":user}],
            )
            text = resp.content[0].text
            m = re.search(r"\{[^}]+\}", text, re.DOTALL)
            if m:
                scores = json.loads(m.group(0))
                if all(k in scores and isinstance(scores[k],(int,float)) and 1<=scores[k]<=5 for k in CRITERIA):
                    return {k:int(scores[k]) for k in CRITERIA}
            if attempt < max_retries: time.sleep(0.5); continue
            return {k:None for k in CRITERIA}
        except Exception:
            if attempt < max_retries: time.sleep(1); continue
            return {k:None for k in CRITERIA}

def main():
    df = pd.read_csv("falcon3_all_with_text.csv")
    df = df[df["generated_text"].notna() & (df["generated_text"].str.len() > 10)]
    # Sample 80 per method (DRY, none = 2 methods, 160 total)
    import random
    sampled = []
    for method in sorted(df["method_id"].unique()):
        sub = df[df["method_id"]==method]
        n = min(80, len(sub))
        sampled.append(sub.sample(n=n, random_state=42))
    sdf = pd.concat(sampled).reset_index(drop=True)
    print(f"Scoring {len(sdf)} outputs", flush=True)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key: print("ERROR: ANTHROPIC_API_KEY not set"); sys.exit(1)
    client = anthropic.Anthropic(api_key=api_key)

    sys.path.insert(0, "src")
    from prompts import generate_all_prompts
    pid_text = {p["id"]: p["text"] for p in generate_all_prompts()}

    results = []
    for i, row in sdf.iterrows():
        pid = row["prompt_id"]
        ptext = pid_text.get(pid, pid)
        scores = score_single(client, ptext, row["generated_text"])
        results.append({
            "prompt_id": pid, "model_id": row["model_id"],
            "method_id": row["method_id"], "seed": row["seed"],
            **scores,
        })
        if (i+1) % 20 == 0:
            done = pd.DataFrame(results)
            d = done[done.method_id=="dry"][CRITERIA].mean()
            n = done[done.method_id=="none"][CRITERIA].mean()
            print(f"  [{i+1}/{len(sdf)}] DRY rep_avoid={d.get('repetition_avoidance',0):.2f} "
                  f"none rep_avoid={n.get('repetition_avoidance',0):.2f}", flush=True)
        time.sleep(0.15)

    df_out = pd.DataFrame(results)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"criteria_judge_falcon3_sonnet_{ts}.csv"
    df_out.to_csv(out, index=False)
    print(f"\nSaved {out}", flush=True)

    # Summary
    means = df_out.groupby('method_id')[CRITERIA].mean().round(2)
    print('\nMethod means:')
    print(means.to_string())
    print('\nDRY vs none deltas:')
    if 'dry' in means.index and 'none' in means.index:
        delta = (means.loc['dry'] - means.loc['none']).round(2)
        print(delta.to_dict())

if __name__ == "__main__":
    main()
