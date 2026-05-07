"""Latency benchmark for Mistral-7B with DRY and baselines.

Mirrors src/run_extended.py latency benchmarks (Qwen 1.5B, 7B already in paper)
to extend the latency-overhead claim to a third tokenizer family.
Outputs per-method tokens/sec and DRY overhead vs. baseline.
"""
import sys, os, time
import numpy as np, pandas as pd
import torch
from pathlib import Path
from datetime import datetime

os.chdir(os.path.dirname(os.path.abspath(__file__)) if os.path.dirname(os.path.abspath(__file__)) else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import MODELS, DECODING_REGIMES
from samplers import build_sampler_config
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

MODELS["mistral-7b"] = {
    "name": "unsloth/mistral-7b-instruct-v0.3",
    "scale_bucket": "7B-8B",
    "tokenizer_family": "mistral",
}

ctx_lens = [128, 256, 512, 1024, 2048]
methods = {
    "none": {},
    "repetition_penalty": {"repetition_penalty": 1.10},
    "dry": {"dry_multiplier": 0.8, "dry_base": 1.75,
            "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
    "no_repeat_ngram": {"no_repeat_ngram_size": 6},
}
n_warmup, n_trials, gen_tokens = 2, 5, 128

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)
model_info = MODELS["mistral-7b"]
print(f"Loading {model_info['name']}", flush=True)
tok = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_info["name"], torch_dtype=torch.float16,
    device_map="auto", trust_remote_code=True,
)
model.eval()
print("Model loaded.", flush=True)

results = []
for ctx_len in ctx_lens:
    filler = "The quick brown fox jumps over the lazy dog. " * (ctx_len // 10 + 1)
    inputs = tok(filler, return_tensors="pt", truncation=True, max_length=ctx_len)
    input_ids = inputs["input_ids"].to(device)
    actual_ctx = input_ids.shape[1]
    for method_id, params in methods.items():
        gen_kwargs, processors = build_sampler_config(method_id, params, tok)
        processor_list = LogitsProcessorList(processors) if processors else None
        regime = DECODING_REGIMES["regime_a"].copy()
        regime.update(gen_kwargs)
        for _ in range(n_warmup):
            with torch.no_grad():
                model.generate(input_ids, max_new_tokens=gen_tokens,
                               logits_processor=processor_list,
                               pad_token_id=tok.pad_token_id, **regime)
        times = []
        for trial in range(n_trials):
            set_seed(42 + trial)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(input_ids, max_new_tokens=gen_tokens,
                                     logits_processor=processor_list,
                                     pad_token_id=tok.pad_token_id, **regime)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t1 = time.perf_counter()
            n_gen = out.shape[1] - input_ids.shape[1]
            times.append((t1-t0, n_gen))
        mean_time = np.mean([t for t,_ in times])
        mean_tok = np.mean([n for _,n in times])
        tps = mean_tok / mean_time if mean_time > 0 else 0
        std_time = np.std([t for t,_ in times])
        rec = {"model_id":"mistral-7b","context_length":actual_ctx,
               "method_id":method_id,"mean_time_s":round(mean_time,4),
               "std_time_s":round(std_time,4),
               "mean_tokens_generated":round(mean_tok,1),
               "tokens_per_second":round(tps,1),"n_trials":n_trials}
        results.append(rec)
        print(f"  ctx={actual_ctx:5d} {method_id:20s} {tps:7.1f} tok/s ({mean_time:.3f}s±{std_time:.3f})", flush=True)

if sys.platform == "win32":
    out_root = Path("C:/Users/" + os.environ.get("USERNAME","user") + "/DRY")
else:
    out_root = Path.home() / "DRY"
df = pd.DataFrame(results)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = out_root / f"latency_mistral_{ts}.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved {out_path}", flush=True)

# Compute DRY overhead
print("\nDRY overhead vs. no intervention:")
for ctx in ctx_lens:
    n_tps = df[(df.context_length>=ctx*0.9) & (df.context_length<=ctx*1.1) & (df.method_id=="none")]["tokens_per_second"].values
    d_tps = df[(df.context_length>=ctx*0.9) & (df.context_length<=ctx*1.1) & (df.method_id=="dry")]["tokens_per_second"].values
    if len(n_tps) and len(d_tps):
        overhead = (n_tps[0] - d_tps[0]) / n_tps[0] * 100
        print(f"  ctx={ctx}: none={n_tps[0]:.1f} tok/s, dry={d_tps[0]:.1f} tok/s, overhead={overhead:.2f}%", flush=True)
