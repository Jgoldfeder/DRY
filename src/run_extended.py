"""
Extended experiments for NeurIPS revision:
  1. Qwen2.5-14B-Instruct on the 5090 (32GB)
  2. Contrastive decoding baseline on all models
  3. Latency benchmarks at various context lengths

Usage:
    uv run python src/run_extended.py 14b          # Run 14B model experiments
    uv run python src/run_extended.py contrastive   # Run contrastive decoding
    uv run python src/run_extended.py latency       # Run latency benchmarks
    uv run python src/run_extended.py all            # Run everything
"""

import sys
import os
import time
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import (
    ExperimentRunner, MODELS, DECODING_REGIMES, SEEDS,
    format_prompt,
)
from samplers import build_sampler_config, get_sequence_breaker_ids, DRYLogitsProcessor
from prompts import generate_all_prompts
from metrics import compute_all_metrics
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed,
)


# ── 14B Model ──────────────────────────────────────────────────────────────

EXTENDED_MODELS = {
    "qwen2.5-14b": {
        "name": "unsloth/Qwen2.5-14B-Instruct",
        "scale_bucket": "14B-15B",
        "tokenizer_family": "qwen",
    },
}

def run_14b_experiment():
    """Run full benchmark on Qwen2.5-14B-Instruct."""
    # Add to MODELS registry
    MODELS.update(EXTENDED_MODELS)

    focused_methods = {
        "none": [{}],
        "repetition_penalty": [{"repetition_penalty": 1.10}],
        "presence_penalty": [{"presence_penalty": 0.50}],
        "frequency_penalty": [{"frequency_penalty": 0.50}],
        "no_repeat_ngram": [{"no_repeat_ngram_size": 6}],
        "dry": [
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2,
             "dry_sequence_breakers": "default"},
        ],
        "placebo_intervention_matched": [
            {"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42},
        ],
        "practical_tuned_stack": [{"repetition_penalty": 1.05}],
    }

    output_dir = _get_output_dir()
    runner = ExperimentRunner(
        output_dir=output_dir,
        models=["qwen2.5-14b"],
        regimes=["regime_a"],
        templates=["chatml_style"],
        seeds=[42, 123],
        split="test",
        methods=list(focused_methods.keys()),
    )
    results = runner.run_benchmark(focused_methods)
    print(f"\n14B experiment complete: {len(results)} generations")
    return results


# ── Contrastive Decoding ───────────────────────────────────────────────────

class ContrastiveDecodingProcessor:
    """
    Contrastive decoding (Li et al., 2023): at each step, score tokens by
      score(v) = log p_expert(v) - beta * log p_amateur(v)
    but only consider tokens where p_expert(v) >= alpha * max(p_expert).

    We implement this as a wrapper that runs both models and adjusts logits.
    """

    def __init__(self, amateur_model, expert_tokenizer, amateur_tokenizer,
                 alpha=0.1, beta=0.5):
        self.amateur_model = amateur_model
        self.expert_tokenizer = expert_tokenizer
        self.amateur_tokenizer = amateur_tokenizer
        self.alpha = alpha
        self.beta = beta

    def adjust_logits(self, expert_logits, input_ids):
        """Adjust expert logits using amateur model's distribution."""
        with torch.no_grad():
            amateur_outputs = self.amateur_model(input_ids)
            amateur_logits = amateur_outputs.logits[:, -1, :]

        # Truncate to matching vocab size
        min_vocab = min(expert_logits.shape[-1], amateur_logits.shape[-1])
        expert_logits_v = expert_logits[:, :min_vocab]
        amateur_logits_v = amateur_logits[:, :min_vocab]

        # Confidence mask: only tokens with p_expert >= alpha * max(p_expert)
        expert_probs = torch.softmax(expert_logits_v, dim=-1)
        max_prob = expert_probs.max(dim=-1, keepdim=True).values
        mask = expert_probs >= self.alpha * max_prob

        # Contrastive score
        cd_logits = expert_logits_v - self.beta * amateur_logits_v

        # Apply mask: set low-confidence tokens to -inf
        cd_logits[~mask] = float('-inf')

        # If vocab sizes differ, pad back
        if expert_logits.shape[-1] > min_vocab:
            padding = torch.full(
                (cd_logits.shape[0], expert_logits.shape[-1] - min_vocab),
                float('-inf'), device=cd_logits.device
            )
            cd_logits = torch.cat([cd_logits, padding], dim=-1)

        return cd_logits


def run_contrastive_experiment(model_ids=None):
    """
    Run contrastive decoding on specified models.
    Uses Qwen2.5-1.5B as the amateur for Qwen models,
    and Llama-3.2-1B for Llama models.
    """
    if model_ids is None:
        model_ids = ["qwen2.5-7b", "llama3.2-3b"]

    amateur_map = {
        "qwen": "unsloth/Qwen2.5-1.5B-Instruct",
        "llama": "unsloth/Llama-3.2-1B-Instruct",
    }

    all_prompts = generate_all_prompts()
    test_prompts = [p for p in all_prompts if p["split"] == "test"]

    output_dir = Path(_get_output_dir())
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for model_id in model_ids:
        model_info = MODELS[model_id]
        tok_family = model_info["tokenizer_family"]
        amateur_name = amateur_map[tok_family]

        print(f"\n{'='*60}")
        print(f"Contrastive Decoding: {model_info['name']} (expert)")
        print(f"  Amateur: {amateur_name}")
        print(f"{'='*60}")

        # Load expert
        print("Loading expert model...")
        expert_tok = AutoTokenizer.from_pretrained(model_info["name"], trust_remote_code=True)
        if expert_tok.pad_token is None:
            expert_tok.pad_token = expert_tok.eos_token
        expert_model = AutoModelForCausalLM.from_pretrained(
            model_info["name"], torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )
        expert_model.eval()

        # Load amateur
        print("Loading amateur model...")
        amateur_tok = AutoTokenizer.from_pretrained(amateur_name, trust_remote_code=True)
        if amateur_tok.pad_token is None:
            amateur_tok.pad_token = amateur_tok.eos_token
        amateur_model = AutoModelForCausalLM.from_pretrained(
            amateur_name, torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )
        amateur_model.eval()

        cd = ContrastiveDecodingProcessor(
            amateur_model, expert_tok, amateur_tok,
            alpha=0.1, beta=0.5,
        )

        for seed in [42, 123]:
            set_seed(seed)
            for prompt in tqdm(test_prompts, desc=f"{model_id}/seed={seed}"):
                formatted = format_prompt(prompt["text"], "chatml_style", expert_tok)
                inputs = expert_tok(formatted, return_tensors="pt", truncation=True, max_length=4096)
                input_ids = inputs["input_ids"].to(device)
                prompt_token_ids = input_ids[0].tolist()

                # Manual generation loop for contrastive decoding
                max_new = prompt["max_new_tokens"]
                generated_ids = []
                cur_ids = input_ids.clone()
                start_time = time.time()

                for step in range(max_new):
                    with torch.no_grad():
                        outputs = expert_model(cur_ids)
                        expert_logits = outputs.logits[:, -1, :]

                    # Apply contrastive adjustment
                    cd_logits = cd.adjust_logits(expert_logits, cur_ids)

                    # Temperature + sampling
                    probs = torch.softmax(cd_logits, dim=-1)
                    # Handle all -inf case
                    if probs.sum() == 0 or torch.isnan(probs).any():
                        probs = torch.softmax(expert_logits, dim=-1)

                    next_token = torch.multinomial(probs, num_samples=1)
                    generated_ids.append(next_token.item())
                    cur_ids = torch.cat([cur_ids, next_token], dim=-1)

                    # Check EOS
                    if next_token.item() == expert_tok.eos_token_id:
                        break

                gen_time = time.time() - start_time
                gen_text = expert_tok.decode(generated_ids, skip_special_tokens=True)
                finish = "eos" if len(generated_ids) < max_new else "length"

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
                    "model_id": model_id,
                    "model_name": model_info["name"],
                    "scale_bucket": model_info["scale_bucket"],
                    "tokenizer_family": tok_family,
                    "regime_id": "regime_a",
                    "method_id": "contrastive_decoding",
                    "method_params": {"alpha": 0.1, "beta": 0.5,
                                      "amateur": amateur_name},
                    "seed": seed,
                    "max_new_tokens": max_new,
                    "generated_text": gen_text,
                    "finish_reason": finish,
                    "gen_time_seconds": gen_time,
                    "tokens_per_second": len(generated_ids) / gen_time if gen_time > 0 else 0,
                    "num_generated_tokens": len(generated_ids),
                    "num_prompt_tokens": len(prompt_token_ids),
                    **metrics,
                }
                results.append(record)

        # Free models
        del expert_model, amateur_model
        torch.cuda.empty_cache()

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = output_dir / "metrics" / f"contrastive_{timestamp}.csv"

    metric_cols = [
        "prompt_id", "prompt_family", "split", "template_id",
        "model_id", "scale_bucket", "tokenizer_family",
        "regime_id", "method_id", "seed",
        "ser_at_4", "ser_at_8", "mmsl", "rep_4", "rep_8",
        "loop_free_length", "prompt_echo_rate", "self_loop_rate",
        "distinct_4", "compression_ratio",
        "generated_length_tokens", "generated_length_chars",
        "finish_reason", "gen_time_seconds", "tokens_per_second",
    ]

    rows = []
    for r in results:
        row = {col: r.get(col) for col in metric_cols}
        row["method_params_str"] = json.dumps(r.get("method_params", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"\nContrastive decoding results: {save_path}")
    print(f"  {len(df)} generations")

    # Also save raw JSONL
    jsonl_path = output_dir / "raw" / f"contrastive_{timestamp}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in results:
            rec = {k: v for k, v in r.items()
                   if k not in ("generated_token_ids", "prompt_token_ids")}
            f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")

    return results


# ── Latency Benchmarks ─────────────────────────────────────────────────────

def run_latency_benchmarks(model_ids=None):
    """
    Measure DRY overhead vs baselines at various context lengths.
    Reports tokens/sec and wall-clock time per generation.
    """
    if model_ids is None:
        model_ids = ["qwen2.5-1.5b", "qwen2.5-7b"]

    context_lengths = [128, 256, 512, 1024, 2048]
    methods = {
        "none": {},
        "repetition_penalty": {"repetition_penalty": 1.10},
        "dry": {"dry_multiplier": 0.8, "dry_base": 1.75,
                "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        "no_repeat_ngram": {"no_repeat_ngram_size": 6},
    }
    n_warmup = 2
    n_trials = 5
    gen_tokens = 128

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []

    for model_id in model_ids:
        model_info = MODELS[model_id]
        print(f"\nLatency benchmark: {model_info['name']}")

        tokenizer = AutoTokenizer.from_pretrained(
            model_info["name"], trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_info["name"], torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )
        model.eval()

        for ctx_len in context_lengths:
            # Create a synthetic prompt of approximately ctx_len tokens
            filler = "The quick brown fox jumps over the lazy dog. " * (ctx_len // 10 + 1)
            inputs = tokenizer(filler, return_tensors="pt", truncation=True,
                               max_length=ctx_len)
            input_ids = inputs["input_ids"].to(device)
            actual_ctx = input_ids.shape[1]

            for method_id, params in methods.items():
                gen_kwargs, processors = build_sampler_config(
                    method_id, params, tokenizer)
                processor_list = LogitsProcessorList(processors) if processors else None

                regime = DECODING_REGIMES["regime_a"].copy()
                regime.update(gen_kwargs)

                # Warmup
                for _ in range(n_warmup):
                    with torch.no_grad():
                        model.generate(
                            input_ids, max_new_tokens=gen_tokens,
                            logits_processor=processor_list,
                            pad_token_id=tokenizer.pad_token_id,
                            **regime,
                        )

                # Timed trials
                times = []
                for trial in range(n_trials):
                    set_seed(42 + trial)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        out = model.generate(
                            input_ids, max_new_tokens=gen_tokens,
                            logits_processor=processor_list,
                            pad_token_id=tokenizer.pad_token_id,
                            **regime,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    n_gen = out.shape[1] - input_ids.shape[1]
                    times.append((t1 - t0, n_gen))

                mean_time = np.mean([t for t, _ in times])
                mean_tokens = np.mean([n for _, n in times])
                tps = mean_tokens / mean_time if mean_time > 0 else 0
                std_time = np.std([t for t, _ in times])

                results.append({
                    "model_id": model_id,
                    "context_length": actual_ctx,
                    "method_id": method_id,
                    "mean_time_s": round(mean_time, 4),
                    "std_time_s": round(std_time, 4),
                    "mean_tokens_generated": round(mean_tokens, 1),
                    "tokens_per_second": round(tps, 1),
                    "n_trials": n_trials,
                })

                print(f"  ctx={actual_ctx:4d} | {method_id:25s} | "
                      f"{tps:7.1f} tok/s | {mean_time:.3f}s +/- {std_time:.3f}s")

        del model
        torch.cuda.empty_cache()

    # Save
    output_dir = Path(_get_output_dir())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(results)
    save_path = output_dir / "metrics" / f"latency_{timestamp}.csv"
    df.to_csv(save_path, index=False)
    print(f"\nLatency results: {save_path}")
    return df


# ── Helpers ────────────────────────────────────────────────────────────────

def _get_output_dir():
    """Return platform-appropriate output directory."""
    if sys.platform == "win32":
        return "C:/Users/" + os.environ.get("USERNAME", "user") + "/DRY/artifacts"
    else:
        return str(Path.home() / "DRY" / "artifacts")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "14b":
        run_14b_experiment()
    elif mode == "contrastive":
        models = sys.argv[2:] if len(sys.argv) > 2 else None
        run_contrastive_experiment(models)
    elif mode == "latency":
        models = sys.argv[2:] if len(sys.argv) > 2 else None
        run_latency_benchmarks(models)
    elif mode == "all":
        print("Running all extended experiments...")
        run_latency_benchmarks()
        run_contrastive_experiment()
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_mem > 28e9:
            run_14b_experiment()
        else:
            print("Skipping 14B (need >28GB VRAM)")
    else:
        print(f"Usage: python run_extended.py [14b|contrastive|latency|all]")


if __name__ == "__main__":
    main()
