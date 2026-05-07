"""Fill 14B presence_penalty coverage for seeds 42/123 up to full 168 prompts.

Currently have 66 prompts/seed. Goal: 168 per seed. So 102 missing per seed × 2 seeds = 204 gens.
"""
import sys, os, json, torch, time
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

MODELS["qwen2.5-14b"] = {
    "name": "unsloth/Qwen2.5-14B-Instruct",
    "scale_bucket": "14B-15B",
    "tokenizer_family": "qwen",
}

METHOD_ID = "presence_penalty"
METHOD_PARAMS = {"presence_penalty": 1.0}
SEEDS = [42, 123]

if sys.platform == "win32":
    output_dir = Path("C:/Users/" + os.environ.get("USERNAME", "user") + "/DRY/artifacts")
else:
    output_dir = Path.home() / "DRY" / "artifacts"

completed = set()
for cp in sorted(output_dir.glob("raw/*.jsonl")):
    try:
        with open(cp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if (r.get("model_id") == "qwen2.5-14b"
                    and r.get("method_id") == METHOD_ID
                    and r.get("seed") in SEEDS
                    and r.get("regime_id", "regime_a") == "regime_a"):
                    completed.add((r["prompt_id"], r["seed"]))
    except Exception:
        pass
print(f"Already completed: {len(completed)}", flush=True)

all_prompts = generate_all_prompts()
test_prompts = [p for p in all_prompts if p["split"] == "test"]
remaining = []
for seed in SEEDS:
    for prompt in test_prompts:
        if (prompt["id"], seed) not in completed:
            remaining.append((seed, prompt))
print(f"Remaining: {len(remaining)}", flush=True)

if not remaining:
    print("Nothing to run.", flush=True)
    sys.exit(0)

model_info = MODELS["qwen2.5-14b"]
print(f"Loading {model_info['name']}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_info["name"], torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
)
model.eval()
print("Model loaded.", flush=True)

results = []
regime = DECODING_REGIMES["regime_a"].copy()
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for i, (seed, prompt) in enumerate(tqdm(remaining, desc="14B presence fill")):
    set_seed(seed)
    formatted = format_prompt(prompt["text"], "chatml_style", tokenizer)
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=4096)
    input_ids = inputs["input_ids"].to(model.device)
    prompt_token_ids = input_ids[0].tolist()

    gen_kwargs, processors = build_sampler_config(METHOD_ID, METHOD_PARAMS, tokenizer)
    processor_list = LogitsProcessorList(processors) if processors else None
    gen_regime = regime.copy()
    gen_regime.update(gen_kwargs)

    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids, max_new_tokens=prompt.get("max_new_tokens", 256),
            logits_processor=processor_list, pad_token_id=tokenizer.pad_token_id, **gen_regime,
        )
    gen_time = time.time() - start
    generated_ids = output[0][input_ids.shape[1]:].tolist()
    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    finish = "eos" if len(generated_ids) < prompt.get("max_new_tokens", 256) else "length"
    metrics = compute_all_metrics(
        gen_text, generated_ids, formatted, prompt_token_ids,
        copy_target=prompt.get("copy_target"), finish_reason=finish,
    )

    record = {
        "prompt_id": prompt["id"], "prompt_family": prompt["family"],
        "split": "test", "template_id": "chatml_style",
        "model_id": "qwen2.5-14b", "model_name": model_info["name"],
        "scale_bucket": model_info["scale_bucket"],
        "tokenizer_family": model_info["tokenizer_family"],
        "regime_id": "regime_a", "method_id": METHOD_ID,
        "method_params": METHOD_PARAMS, "seed": seed,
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
        cp_path = output_dir / "raw" / f"14b_pres_fill_ckpt_{timestamp}_{i+1}.jsonl"
        with open(cp_path, "w", encoding="utf-8") as f:
            for r in results[-50:]:
                f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
        print(f"  Checkpoint: {cp_path.name}", flush=True)

results_path = output_dir / "raw" / f"results_14b_pres_fill_{timestamp}.jsonl"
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
metrics_path = output_dir / "metrics" / f"metrics_14b_pres_fill_{timestamp}.csv"
df.to_csv(metrics_path, index=False)
print(f"\nDone: {len(results)} gens at {results_path}")
print(df.groupby(['seed']).agg(ser4=('ser_at_4','mean'), n=('ser_at_4','count')).round(4).to_string())
