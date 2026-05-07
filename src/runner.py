"""
Main experiment runner for the DRY benchmark.

Orchestrates: model loading, prompt iteration, generation with each method,
metric computation, and result logging.
"""

import json
import os
import time
import hashlib
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    set_seed,
)

from samplers import build_sampler_config, get_sequence_breaker_ids
from prompts import generate_all_prompts, save_prompts
from metrics import compute_all_metrics


# =============================================================================
# Configuration
# =============================================================================

MODELS = {
    "qwen2.5-1.5b": {
        "name": "unsloth/Qwen2.5-1.5B-Instruct",
        "scale_bucket": "1B-2B",
        "tokenizer_family": "qwen",
    },
    "qwen2.5-3b": {
        "name": "unsloth/Qwen2.5-3B-Instruct",
        "scale_bucket": "3B-4B",
        "tokenizer_family": "qwen",
    },
    "qwen2.5-7b": {
        "name": "unsloth/Qwen2.5-7B-Instruct",
        "scale_bucket": "7B-8B",
        "tokenizer_family": "qwen",
    },
    "llama3.2-1b": {
        "name": "unsloth/Llama-3.2-1B-Instruct",
        "scale_bucket": "1B-2B",
        "tokenizer_family": "llama",
    },
    "llama3.2-3b": {
        "name": "unsloth/Llama-3.2-3B-Instruct",
        "scale_bucket": "3B-4B",
        "tokenizer_family": "llama",
    },
}

DECODING_REGIMES = {
    "regime_a": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "do_sample": True},
    "regime_b": {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "do_sample": True},
}

# Core methods with their parameter grids for pilot tuning
METHOD_CONFIGS = {
    "none": [{}],
    "repetition_penalty": [
        {"repetition_penalty": v} for v in [1.02, 1.05, 1.10, 1.15, 1.20, 1.30]
    ],
    "presence_penalty": [
        {"presence_penalty": v} for v in [0.10, 0.25, 0.50, 0.75, 1.00, 1.50]
    ],
    "frequency_penalty": [
        {"frequency_penalty": v} for v in [0.10, 0.25, 0.50, 0.75, 1.00, 1.50]
    ],
    "no_repeat_ngram": [
        {"no_repeat_ngram_size": v} for v in [4, 5, 6, 7, 8, 10]
    ],
    "dry": [
        {"dry_multiplier": m, "dry_base": b, "dry_allowed_length": a, "dry_sequence_breakers": s}
        for m in [0.4, 0.8, 1.2]
        for b in [1.75, 2.0]
        for a in [2, 3]
        for s in ["default", "none"]
    ],
    "placebo_intervention_matched": [
        {"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42},
    ],
    "practical_tuned_stack": [
        {"repetition_penalty": rp, "temperature": t}
        for rp in [1.02, 1.05, 1.10]
        for t in [0.8, 1.0]
    ],
}

# Reduced grids for full benchmark (best configs from pilot)
FULL_METHOD_CONFIGS = None  # Set after pilot

SEEDS = [42, 123, 456]

TEMPLATES = {
    "plain_completion": "{prompt}",
    "chatml_style": "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    "llama_instruct": "[INST] {prompt} [/INST] ",
    "speaker_label": "User: {prompt}\nAssistant: ",
}


def format_prompt(prompt_text: str, template_id: str, tokenizer) -> str:
    """Apply template to prompt text."""
    if template_id == "chatml_style" and hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": prompt_text}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return TEMPLATES.get(template_id, "{prompt}").format(prompt=prompt_text)


class ExperimentRunner:
    def __init__(
        self,
        output_dir: str = "C:/DRY/artifacts",
        models: Optional[List[str]] = None,
        regimes: Optional[List[str]] = None,
        templates: Optional[List[str]] = None,
        seeds: Optional[List[int]] = None,
        split: str = "dev",
        methods: Optional[List[str]] = None,
        max_prompts_per_family: Optional[int] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "raw").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)

        self.model_ids = models or ["qwen2.5-1.5b"]
        self.regime_ids = regimes or ["regime_a"]
        self.template_ids = templates or ["chatml_style"]
        self.seeds = seeds or SEEDS
        self.split = split
        self.method_ids = methods or list(METHOD_CONFIGS.keys())
        self.max_prompts_per_family = max_prompts_per_family

        # Generate and filter prompts
        all_prompts = generate_all_prompts()
        self.prompts = [p for p in all_prompts if p["split"] == split]
        if max_prompts_per_family:
            filtered = []
            family_counts = {}
            for p in self.prompts:
                fam = p["family"]
                family_counts[fam] = family_counts.get(fam, 0) + 1
                if family_counts[fam] <= max_prompts_per_family:
                    filtered.append(p)
            self.prompts = filtered

        self.results = []
        self.current_model = None
        self.current_tokenizer = None
        self.current_model_id = None

    def load_model(self, model_id: str):
        """Load model and tokenizer."""
        if self.current_model_id == model_id:
            return

        model_info = MODELS[model_id]
        print(f"\nLoading model: {model_info['name']}...")
        start = time.time()

        # Free previous model
        if self.current_model is not None:
            del self.current_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.current_tokenizer = AutoTokenizer.from_pretrained(
            model_info["name"],
            trust_remote_code=True,
        )
        if self.current_tokenizer.pad_token is None:
            self.current_tokenizer.pad_token = self.current_tokenizer.eos_token

        # Use MPS on Apple Silicon, CUDA elsewhere, CPU as fallback
        if torch.backends.mps.is_available():
            _device_map = None  # load to CPU, then .to(mps) below
            _target_device = "mps"
        elif torch.cuda.is_available():
            _device_map = "auto"
            _target_device = None
        else:
            _device_map = "auto"
            _target_device = None

        self.current_model = AutoModelForCausalLM.from_pretrained(
            model_info["name"],
            torch_dtype=torch.float16,
            device_map=_device_map,
            trust_remote_code=True,
        )
        if _target_device == "mps":
            self.current_model = self.current_model.to("mps")
        self.current_model.eval()
        self.current_model_id = model_id

        elapsed = time.time() - start
        try:
            mem = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
        except Exception:
            mem = 0
        print(f"  Loaded in {elapsed:.1f}s, GPU memory: {mem:.1f} GB")

    def generate_single(
        self,
        prompt_text: str,
        max_new_tokens: int,
        method_id: str,
        method_params: dict,
        regime_id: str,
        seed: int,
    ) -> Dict[str, Any]:
        """Run a single generation."""
        set_seed(seed)

        # Build generation config
        regime = DECODING_REGIMES[regime_id].copy()
        gen_kwargs, processors = build_sampler_config(
            method_id, method_params, self.current_tokenizer
        )
        regime.update(gen_kwargs)

        # Tokenize
        inputs = self.current_tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=4096
        )
        input_ids = inputs["input_ids"].to(self.current_model.device)
        prompt_token_ids = input_ids[0].tolist()

        # Generate with timing
        processor_list = LogitsProcessorList(processors) if processors else None

        start_time = time.time()
        with torch.no_grad():
            outputs = self.current_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                logits_processor=processor_list,
                pad_token_id=self.current_tokenizer.pad_token_id,
                **regime,
            )
        gen_time = time.time() - start_time

        # Extract generated tokens only
        gen_token_ids = outputs[0][len(prompt_token_ids):].tolist()
        gen_text = self.current_tokenizer.decode(gen_token_ids, skip_special_tokens=True)

        # Determine finish reason
        finish_reason = "length" if len(gen_token_ids) >= max_new_tokens else "eos"

        tokens_per_second = len(gen_token_ids) / gen_time if gen_time > 0 else 0

        return {
            "generated_text": gen_text,
            "generated_token_ids": gen_token_ids,
            "prompt_token_ids": prompt_token_ids,
            "finish_reason": finish_reason,
            "gen_time_seconds": gen_time,
            "tokens_per_second": tokens_per_second,
            "num_generated_tokens": len(gen_token_ids),
            "num_prompt_tokens": len(prompt_token_ids),
        }

    def run_benchmark(self, method_configs: Optional[Dict] = None):
        """Run the full benchmark matrix."""
        configs = method_configs or METHOD_CONFIGS

        total_runs = self._estimate_total_runs(configs)
        print(f"\n{'='*60}")
        print(f"DRY Benchmark - {self.split} split")
        print(f"Models: {self.model_ids}")
        print(f"Regimes: {self.regime_ids}")
        print(f"Templates: {self.template_ids}")
        print(f"Methods: {self.method_ids}")
        print(f"Seeds: {self.seeds}")
        print(f"Prompts: {len(self.prompts)}")
        print(f"Estimated total generations: {total_runs}")
        print(f"{'='*60}\n")

        run_count = 0
        with tqdm(total=total_runs, desc="Generating") as pbar:
            for model_id in self.model_ids:
                self.load_model(model_id)
                model_info = MODELS[model_id]

                for regime_id in self.regime_ids:
                    for template_id in self.template_ids:
                        for method_id in self.method_ids:
                            if method_id not in configs:
                                continue
                            param_grid = configs[method_id]

                            for params in param_grid:
                                for seed in self.seeds:
                                    for prompt in self.prompts:
                                        # Format prompt with template
                                        formatted = format_prompt(
                                            prompt["text"], template_id,
                                            self.current_tokenizer
                                        )

                                        try:
                                            result = self.generate_single(
                                                formatted,
                                                prompt["max_new_tokens"],
                                                method_id,
                                                {**params, "seed": seed},
                                                regime_id,
                                                seed,
                                            )

                                            # Compute metrics
                                            copy_target = prompt.get("copy_target")
                                            metrics = compute_all_metrics(
                                                result["generated_text"],
                                                result["generated_token_ids"],
                                                formatted,
                                                result["prompt_token_ids"],
                                                copy_target=copy_target,
                                                finish_reason=result["finish_reason"],
                                            )

                                            record = {
                                                "prompt_id": prompt["id"],
                                                "prompt_family": prompt["family"],
                                                "split": prompt["split"],
                                                "template_id": template_id,
                                                "model_id": model_id,
                                                "model_name": model_info["name"],
                                                "scale_bucket": model_info["scale_bucket"],
                                                "tokenizer_family": model_info["tokenizer_family"],
                                                "regime_id": regime_id,
                                                "method_id": method_id,
                                                "method_params": params,
                                                "seed": seed,
                                                "max_new_tokens": prompt["max_new_tokens"],
                                                "generated_text": result["generated_text"],
                                                "finish_reason": result["finish_reason"],
                                                "gen_time_seconds": result["gen_time_seconds"],
                                                "tokens_per_second": result["tokens_per_second"],
                                                "num_generated_tokens": result["num_generated_tokens"],
                                                "num_prompt_tokens": result["num_prompt_tokens"],
                                                **metrics,
                                            }
                                            self.results.append(record)

                                        except Exception as e:
                                            print(f"\nERROR: {prompt['id']} / {method_id} / seed={seed}: {e}")
                                            self.results.append({
                                                "prompt_id": prompt["id"],
                                                "prompt_family": prompt["family"],
                                                "split": prompt["split"],
                                                "model_id": model_id,
                                                "method_id": method_id,
                                                "method_params": params,
                                                "seed": seed,
                                                "error": str(e),
                                            })

                                        run_count += 1
                                        pbar.update(1)

                                        # Periodic save
                                        if run_count % 100 == 0:
                                            self._save_checkpoint(run_count)

        # Final save
        self._save_results()
        return self.results

    def _estimate_total_runs(self, configs):
        total = 0
        for method_id in self.method_ids:
            if method_id in configs:
                total += len(configs[method_id])
        return (
            total
            * len(self.model_ids)
            * len(self.regime_ids)
            * len(self.template_ids)
            * len(self.seeds)
            * len(self.prompts)
        )

    def _save_checkpoint(self, run_count):
        path = self.output_dir / "raw" / f"checkpoint_{run_count}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in self.results[-100:]:
                f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")

    def _save_results(self):
        """Save all results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Raw JSONL
        raw_path = self.output_dir / "raw" / f"results_{timestamp}.jsonl"
        with open(raw_path, "w", encoding="utf-8") as f:
            for r in self.results:
                # Don't save full text in JSONL to keep manageable
                record = {k: v for k, v in r.items()
                          if k not in ("generated_token_ids", "prompt_token_ids")}
                f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")

        # Metrics CSV
        metric_cols = [
            "prompt_id", "prompt_family", "split", "template_id",
            "model_id", "scale_bucket", "tokenizer_family",
            "regime_id", "method_id", "seed",
            "ser_at_4", "ser_at_8", "mmsl", "rep_4", "rep_8",
            "loop_free_length", "prompt_echo_rate", "self_loop_rate",
            "distinct_4", "compression_ratio",
            "newline_rate", "line_count",
            "generated_length_tokens", "generated_length_chars",
            "finish_reason", "gen_time_seconds", "tokens_per_second",
        ]
        # Add copy metrics if present
        if any("exact_span_accuracy" in r for r in self.results):
            metric_cols.extend(["exact_span_accuracy", "normalized_edit_distance"])

        rows = []
        for r in self.results:
            if "error" not in r:
                row = {}
                for col in metric_cols:
                    row[col] = r.get(col)
                row["method_params_str"] = json.dumps(r.get("method_params", {}))
                rows.append(row)

        if rows:
            df = pd.DataFrame(rows)
            csv_path = self.output_dir / "metrics" / f"metrics_{timestamp}.csv"
            df.to_csv(csv_path, index=False)
            print(f"\nSaved {len(rows)} results to {csv_path}")

            # Also save a summary
            self._save_summary(df, timestamp)

        print(f"Raw results: {raw_path}")
        return raw_path

    def _save_summary(self, df: pd.DataFrame, timestamp: str):
        """Generate summary tables."""
        summary_path = self.output_dir / "metrics" / f"summary_{timestamp}.csv"

        # Group by method and compute mean metrics
        agg_cols = ["ser_at_4", "ser_at_8", "mmsl", "rep_4", "rep_8",
                     "loop_free_length", "distinct_4", "compression_ratio",
                     "tokens_per_second", "generated_length_tokens"]

        available_cols = [c for c in agg_cols if c in df.columns]

        if available_cols:
            summary = df.groupby(["method_id", "model_id"])[available_cols].agg(["mean", "std"])
            summary.to_csv(summary_path)
            print(f"Summary: {summary_path}")


def run_pilot():
    """Run a quick pilot on dev split with reduced grid."""
    # Minimal pilot: 1 model, 1 regime, 1 template, 1 seed, few prompts per family
    pilot_methods = {
        "none": [{}],
        "repetition_penalty": [{"repetition_penalty": 1.10}],
        "presence_penalty": [{"presence_penalty": 0.50}],
        "frequency_penalty": [{"frequency_penalty": 0.50}],
        "no_repeat_ngram": [{"no_repeat_ngram_size": 6}],
        "dry": [
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        ],
        "placebo_intervention_matched": [{"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42}],
        "practical_tuned_stack": [{"repetition_penalty": 1.05}],
    }

    runner = ExperimentRunner(
        output_dir="C:/DRY/artifacts",
        models=["qwen2.5-1.5b"],
        regimes=["regime_a"],
        templates=["chatml_style"],
        seeds=[42],
        split="dev",
        methods=list(pilot_methods.keys()),
        max_prompts_per_family=3,
    )
    return runner.run_benchmark(pilot_methods)


def run_full_benchmark():
    """Run the full benchmark on test split across all models.

    Focused grid: best operating points from pilot, Pareto-relevant configs.
    Target: ~15K-20K generations, feasible in 12-18 hours on a 3090.
    """
    full_methods = {
        "none": [{}],
        # Best + 2 Pareto-relevant points per baseline
        "repetition_penalty": [
            {"repetition_penalty": v} for v in [1.10, 1.20, 1.30]
        ],
        "presence_penalty": [
            {"presence_penalty": v} for v in [0.25, 0.50, 1.00]
        ],
        "frequency_penalty": [
            {"frequency_penalty": v} for v in [0.25, 0.50, 1.00]
        ],
        "no_repeat_ngram": [
            {"no_repeat_ngram_size": v} for v in [4, 6, 8]
        ],
        # DRY: 6 configs spanning the key axes (multiplier, breakers)
        "dry": [
            {"dry_multiplier": 0.4, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 1.2, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 0.8, "dry_base": 2.0, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "none"},
        ],
        "placebo_intervention_matched": [
            {"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42},
        ],
        "practical_tuned_stack": [
            {"repetition_penalty": 1.05},
            {"repetition_penalty": 1.10},
        ],
    }
    # 22 configs x 3 models x 1 regime x 1 template x 2 seeds x 168 prompts
    # = 22 * 3 * 1 * 1 * 2 * 168 = ~22K gens, ~50h at 8s/gen
    # Still too much. Use 1 config per baseline, 3 DRY configs = 11 total
    # 11 * 3 * 2 * 168 = ~11K, ~24h
    # Better: cut baselines to best point each
    focused_methods = {
        "none": [{}],
        "repetition_penalty": [{"repetition_penalty": 1.10}, {"repetition_penalty": 1.20}],
        "presence_penalty": [{"presence_penalty": 0.50}],
        "frequency_penalty": [{"frequency_penalty": 0.50}],
        "no_repeat_ngram": [{"no_repeat_ngram_size": 6}],
        "dry": [
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 1.2, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
            {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "none"},
        ],
        "placebo_intervention_matched": [{"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42}],
        "practical_tuned_stack": [{"repetition_penalty": 1.05}],
    }
    # 10 configs x 3 models x 2 seeds x 168 prompts = 10,080 gens
    # At ~8s/gen = ~22 hours. Tight but feasible on a 3090.
    runner = ExperimentRunner(
        output_dir="C:/DRY/artifacts",
        models=["qwen2.5-1.5b", "qwen2.5-7b", "llama3.2-3b"],
        regimes=["regime_a"],
        templates=["chatml_style"],
        seeds=[42, 123],
        split="test",
        methods=list(focused_methods.keys()),
    )
    return runner.run_benchmark(focused_methods)


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"

    if mode == "pilot":
        print("Running pilot experiment...")
        run_pilot()
    elif mode == "full":
        print("Running full benchmark...")
        run_full_benchmark()
    else:
        print(f"Unknown mode: {mode}. Use 'pilot' or 'full'.")
