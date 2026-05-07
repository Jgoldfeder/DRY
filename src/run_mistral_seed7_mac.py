"""Run Mistral-7B seed 7 on Mac MPS. Complements lain's seeds 42+123 to close
the 3-seed coverage gap for the cross-family Mistral validation."""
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
from samplers import build_sampler_config
from prompts import generate_all_prompts
from metrics import compute_all_metrics
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

MODELS["mistral-7b"] = {
    "name": "unsloth/mistral-7b-instruct-v0.3",
    "scale_bucket": "7B-8B",
    "tokenizer_family": "mistral",
}

METHODS = {
    "none": {},
    "dry": {
        "dry_multiplier": 0.8, "dry_base": 1.75,
        "dry_allowed_length": 2, "dry_sequence_breakers": "default",
    },
}
SEEDS = [7]

output_dir = Path("/Users/lain/DRY/artifacts")
(output_dir / "raw").mkdir(parents=True, exist_ok=True)
(output_dir / "metrics").mkdir(parents=True, exist_ok=True)

completed = set()
for cp in sorted(output_dir.glob("raw/*.jsonl")):
    try:
        with open(cp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if (r.get("model_id") == "mistral-7b"
                    and r.get("method_id") in METHODS
                    and r.get("seed") in SEEDS
                    and r.get("regime_id", "regime_a") == "regime_a"):
                    completed.add((r["prompt_id"], r["method_id"], r["seed"]))
    except Exception:
        pass
print(f"Already completed: {len(completed)}", flush=True)

all_prompts = generate_all_prompts()
test_prompts = [p for p in all_prompts if p["split"] == "test"]
remaining = []
for method_id, params in METHODS.items():
    for seed in SEEDS:
        for prompt in test_prompts:
            if (prompt["id"], method_id, seed) not in completed:
                remaining.append((method_id, params, seed, prompt))
print(f"Remaining: {len(remaining)}", flush=True)

if not remaining:
    print("Nothing to run.", flush=True)
    sys.exit(0)

model_info = MODELS["mistral-7b"]
print(f"Loading {model_info['name']} on MPS...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_info["name"], torch_dtype=torch.float16,
    trust_remote_code=True,
)
model = model.to("mps")
model.eval()
print("Model loaded on MPS.", flush=True)

results = []
regime = DECODING_REGIMES["regime_a"].copy()
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for i, (method_id, params, seed, prompt) in enumerate(tqdm(remaining, desc="Mistral-7B s7")):
    set_seed(seed)

    formatted = format_prompt(prompt["text"], "chatml_style", tokenizer)
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=4096)
    input_ids = inputs["input_ids"].to("mps")
    prompt_token_ids = input_ids[0].tolist()

    gen_kwargs, processors = build_sampler_config(method_id, params, tokenizer)
    processor_list = LogitsProcessorList(processors) if processors else None

    gen_regime = regime.copy()
    gen_regime.update(gen_kwargs)

    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=prompt.get("max_new_tokens", 256),
            logits_processor=processor_list,
            pad_token_id=tokenizer.pad_token_id,
            **gen_regime,
        )
    gen_time = time.time() - start

    generated_ids = output[0][input_ids.shape[1]:].tolist()
    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    finish = "eos" if len(generated_ids) < prompt.get("max_new_tokens", 256) else "length"

    metrics = compute_all_metrics(
        gen_text, generated_ids, formatted, prompt_token_ids,
        copy_target=prompt.get("copy_target"),
        finish_reason=finish,
    )

    record = {
        "prompt_id": prompt["id"], "prompt_family": prompt["family"],
        "split": "test", "template_id": "chatml_style",
        "model_id": "mistral-7b", "model_name": model_info["name"],
        "scale_bucket": model_info["scale_bucket"],
        "tokenizer_family": model_info["tokenizer_family"],
        "regime_id": "regime_a", "method_id": method_id,
        "method_params": params, "seed": seed,
        "max_new_tokens": prompt.get("max_new_tokens", 256),
        "generated_text": gen_text, "finish_reason": finish,
        "gen_time_seconds": gen_time,
        "tokens_per_second": len(generated_ids) / gen_time if gen_time > 0 else 0,
        "num_generated_tokens": len(generated_ids),
        "num_prompt_tokens": len(prompt_token_ids),
        **metrics,
    }
    results.append(record)

    if (i + 1) % 50 == 0:
        cp_path = output_dir / "raw" / f"mistral_s7_ckpt_{timestamp}_{i+1}.jsonl"
        with open(cp_path, "w", encoding="utf-8") as f:
            for r in results[-50:]:
                f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
        print(f"  Checkpoint: {cp_path.name}", flush=True)

results_path = output_dir / "raw" / f"results_mistral_s7_{timestamp}.jsonl"
with open(results_path, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")

import pandas as pd
cols = ["prompt_id", "prompt_family", "model_id", "method_id", "seed",
        "regime_id", "ser_at_4", "ser_at_8", "mmsl", "rep_4", "rep_8",
        "loop_free_length", "distinct_4", "compression_ratio",
        "generated_length_tokens", "finish_reason",
        "gen_time_seconds", "tokens_per_second"]
df = pd.DataFrame([{c: r.get(c) for c in cols} for r in results])
metrics_path = output_dir / "metrics" / f"metrics_mistral_s7_{timestamp}.csv"
df.to_csv(metrics_path, index=False)

print(f"\nDone: {len(results)} gens at {results_path}")
summary = df.groupby(["method_id", "seed"]).agg(
    ser4=("ser_at_4", "mean"), d4=("distinct_4", "mean"), n=("ser_at_4", "count")
).round(4)
print(summary.to_string())
