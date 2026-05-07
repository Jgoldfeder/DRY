"""Resume the 14B missing methods experiment from checkpoints.

Reads completed (prompt_id, method_id, seed) combos from checkpoint files,
then runs only the remaining ones.
"""
import sys
import os
import json
import torch
import time
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)) if os.path.dirname(os.path.abspath(__file__)) else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import MODELS, DECODING_REGIMES, format_prompt
from samplers import build_sampler_config, get_sequence_breaker_ids
from prompts import generate_all_prompts
from metrics import compute_all_metrics
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

MODELS["qwen2.5-14b"] = {
    "name": "unsloth/Qwen2.5-14B-Instruct",
    "scale_bucket": "14B-15B",
    "tokenizer_family": "qwen",
}

METHODS = {
    "presence_penalty": {"presence_penalty": 0.50},
    "frequency_penalty": {"frequency_penalty": 0.50},
    "no_repeat_ngram": {"no_repeat_ngram_size": 6},
}

SEEDS = [42, 123]

if sys.platform == "win32":
    output_dir = Path("C:/Users/" + os.environ.get("USERNAME", "user") + "/DRY/artifacts")
else:
    output_dir = Path.home() / "DRY" / "artifacts"

# Step 1: Load completed combos from checkpoints
completed = set()
for cp in sorted(output_dir.glob("raw/checkpoint_*.jsonl")):
    # Only read checkpoints from our run (Apr 15-16)
    mtime = os.path.getmtime(cp)
    if mtime < datetime(2026, 4, 15).timestamp():
        continue
    try:
        with open(cp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("model_id") == "qwen2.5-14b" and r.get("method_id") in METHODS:
                    key = (r["prompt_id"], r["method_id"], r["seed"])
                    completed.add(key)
    except Exception as e:
        print(f"  Warning reading {cp.name}: {e}", flush=True)

print(f"Found {len(completed)} completed combos in checkpoints", flush=True)

# Step 2: Build list of remaining work
all_prompts = generate_all_prompts()
test_prompts = [p for p in all_prompts if p["split"] == "test"]
print(f"Test prompts: {len(test_prompts)}", flush=True)

remaining = []
for method_id, params in METHODS.items():
    for seed in SEEDS:
        for prompt in test_prompts:
            key = (prompt["id"], method_id, seed)
            if key not in completed:
                remaining.append((method_id, params, seed, prompt))

print(f"Remaining generations: {len(remaining)}", flush=True)
if not remaining:
    print("Nothing to resume. All done!")
    sys.exit(0)

# Step 3: Load model
model_info = MODELS["qwen2.5-14b"]
print(f"\nLoading model: {model_info['name']}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_info["name"], torch_dtype=torch.float16,
    device_map="auto", trust_remote_code=True,
)
model.eval()
print("Model loaded.", flush=True)

# Step 4: Run remaining generations with periodic saves
results = []
checkpoint_interval = 100
regime = DECODING_REGIMES["regime_a"].copy()

for i, (method_id, params, seed, prompt) in enumerate(tqdm(remaining, desc="Generating")):
    set_seed(seed)

    formatted = format_prompt(prompt["text"], "chatml_style", tokenizer)
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=4096)
    input_ids = inputs["input_ids"].to(model.device)
    prompt_token_ids = input_ids[0].tolist()

    gen_kwargs, processors = build_sampler_config(method_id, params, tokenizer)
    processor_list = LogitsProcessorList(processors) if processors else None

    gen_regime = regime.copy()
    gen_regime.update(gen_kwargs)

    start_time = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=prompt.get("max_new_tokens", 256),
            logits_processor=processor_list,
            pad_token_id=tokenizer.pad_token_id,
            **gen_regime,
        )
    gen_time = time.time() - start_time

    generated_ids = output[0][input_ids.shape[1]:].tolist()
    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    finish = "eos" if len(generated_ids) < prompt.get("max_new_tokens", 256) else "length"

    metrics = compute_all_metrics(
        gen_text, generated_ids, formatted, prompt_token_ids,
        copy_target=prompt.get("copy_target"),
        finish_reason=finish,
    )

    record = {
        "prompt_id": prompt["id"],
        "prompt_family": prompt["family"],
        "split": "test",
        "template_id": "chatml_style",
        "model_id": "qwen2.5-14b",
        "model_name": model_info["name"],
        "scale_bucket": model_info["scale_bucket"],
        "tokenizer_family": model_info["tokenizer_family"],
        "regime_id": "regime_a",
        "method_id": method_id,
        "method_params": params,
        "seed": seed,
        "max_new_tokens": prompt.get("max_new_tokens", 256),
        "generated_text": gen_text,
        "finish_reason": finish,
        "gen_time_seconds": gen_time,
        "tokens_per_second": len(generated_ids) / gen_time if gen_time > 0 else 0,
        "num_generated_tokens": len(generated_ids),
        "num_prompt_tokens": len(prompt_token_ids),
        **metrics,
    }
    results.append(record)

    # Checkpoint
    if (i + 1) % checkpoint_interval == 0:
        cp_path = output_dir / "raw" / f"resume_checkpoint_{i+1}.jsonl"
        with open(cp_path, "w", encoding="utf-8") as f:
            for r in results[-checkpoint_interval:]:
                rec = {k: v for k, v in r.items()}
                f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        print(f"\n  Checkpoint saved: {cp_path.name} ({len(results)} total)", flush=True)

# Step 5: Save final results
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_path = output_dir / "raw" / f"results_14b_missing_{timestamp}.jsonl"
with open(results_path, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")

# Also save metrics CSV
import pandas as pd
metric_cols = [
    "prompt_id", "prompt_family", "model_id", "method_id", "seed",
    "ser_at_4", "ser_at_8", "mmsl", "rep_4", "rep_8",
    "loop_free_length", "distinct_4", "compression_ratio",
    "generated_length_tokens", "finish_reason",
    "gen_time_seconds", "tokens_per_second",
]
rows = [{col: r.get(col) for col in metric_cols} for r in results]
df = pd.DataFrame(rows)
metrics_path = output_dir / "metrics" / f"metrics_14b_missing_{timestamp}.csv"
df.to_csv(metrics_path, index=False)

# Summary
summary = df.groupby("method_id").agg(
    ser_at_4=("ser_at_4", "mean"),
    distinct_4=("distinct_4", "mean"),
    n=("ser_at_4", "count"),
).round(4)
summary_path = output_dir / "metrics" / f"summary_14b_missing_{timestamp}.csv"
summary.to_csv(summary_path)

print(f"\n{'='*60}", flush=True)
print(f"Resume complete: {len(results)} new generations", flush=True)
print(f"Results: {results_path}", flush=True)
print(f"Metrics: {metrics_path}", flush=True)
print(f"\nSummary:", flush=True)
print(summary.to_string(), flush=True)
