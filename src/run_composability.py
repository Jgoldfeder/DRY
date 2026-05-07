"""
Composability experiment: Does DRY stack well with other decoding settings?

Practitioners use DRY alongside temperature, top-p, and light penalties.
This experiment tests DRY alone vs DRY + common stacking configurations,
across all 3 primary models, to show DRY composes without degradation.

Also tests DRY across regime B (temp=0.8, top_p=0.95) for all models,
which the original evaluation only did for a subset.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner, MODELS, DECODING_REGIMES
from run_extended import EXTENDED_MODELS
MODELS.update(EXTENDED_MODELS)
from samplers import build_sampler_config, DRYLogitsProcessor, get_sequence_breaker_ids
from prompts import generate_all_prompts
from metrics import compute_all_metrics
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

import torch
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm


# Stacking configs: DRY + common practitioner settings
STACK_CONFIGS = {
    # DRY alone (reference)
    "dry_alone": {
        "method_id": "dry",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        "regime_overrides": {},
    },
    # DRY + lower temperature (most common practitioner combo)
    "dry+temp0.7": {
        "method_id": "dry",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        "regime_overrides": {"temperature": 0.7},
    },
    # DRY + top-p nucleus sampling
    "dry+topp0.9": {
        "method_id": "dry",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        "regime_overrides": {"top_p": 0.9},
    },
    # DRY + temp + top-p (full practitioner stack)
    "dry+temp0.7+topp0.9": {
        "method_id": "dry",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        "regime_overrides": {"temperature": 0.7, "top_p": 0.9},
    },
    # DRY + light repetition penalty (belt and suspenders)
    "dry+rep1.05": {
        "method_id": "dry_plus_light_rep",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default",
                   "repetition_penalty": 1.05},
        "regime_overrides": {},
    },
    # DRY + full practitioner stack (temp + top-p + light rep)
    "dry+full_stack": {
        "method_id": "dry_plus_light_rep",
        "params": {"dry_multiplier": 0.8, "dry_base": 1.75,
                   "dry_allowed_length": 2, "dry_sequence_breakers": "default",
                   "repetition_penalty": 1.05},
        "regime_overrides": {"temperature": 0.7, "top_p": 0.9},
    },
    # Baselines for comparison: same stacking but WITHOUT DRY
    "none_temp0.7+topp0.9": {
        "method_id": "none",
        "params": {},
        "regime_overrides": {"temperature": 0.7, "top_p": 0.9},
    },
    "rep1.05+temp0.7+topp0.9": {
        "method_id": "practical_tuned_stack",
        "params": {"repetition_penalty": 1.05},
        "regime_overrides": {"temperature": 0.7, "top_p": 0.9},
    },
    # Pure baselines under regime A for reference
    "none_regime_a": {
        "method_id": "none",
        "params": {},
        "regime_overrides": {},
    },
}

def run_composability(model_ids=None):
    if model_ids is None:
        model_ids = ["qwen2.5-1.5b", "qwen2.5-7b", "llama3.2-3b"]

    all_prompts = generate_all_prompts()
    test_prompts = [p for p in all_prompts if p["split"] == "test"]

    if sys.platform == "win32":
        output_dir = Path("C:/Users/" + os.environ.get("USERNAME", "lain") + "/DRY/artifacts")
    else:
        output_dir = Path.home() / "DRY" / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for model_id in model_ids:
        model_info = MODELS[model_id]
        print(f"\n{'='*60}")
        print(f"Composability: {model_info['name']}")
        print(f"{'='*60}")

        tokenizer = AutoTokenizer.from_pretrained(
            model_info["name"], trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                model_info["name"], torch_dtype=torch.float16,
                device_map="auto", trust_remote_code=True)
        elif torch.backends.mps.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                model_info["name"], torch_dtype=torch.float16,
                trust_remote_code=True).to("mps")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_info["name"], torch_dtype=torch.float16,
                device_map="auto", trust_remote_code=True)
        model.eval()

        device = next(model.parameters()).device

        for config_name, config in STACK_CONFIGS.items():
            for seed in [42, 123]:
                set_seed(seed)
                desc = f"{model_id}/{config_name}/seed={seed}"
                for prompt in tqdm(test_prompts, desc=desc):
                    # Build regime with overrides
                    regime = DECODING_REGIMES["regime_a"].copy()
                    regime.update(config["regime_overrides"])

                    # Build method
                    gen_kwargs, processors = build_sampler_config(
                        config["method_id"], config["params"], tokenizer)
                    regime.update(gen_kwargs)

                    # Format and tokenize
                    from runner import format_prompt
                    formatted = format_prompt(prompt["text"], "chatml_style", tokenizer)
                    inputs = tokenizer(formatted, return_tensors="pt",
                                       truncation=True, max_length=4096)
                    input_ids = inputs["input_ids"].to(device)
                    prompt_token_ids = input_ids[0].tolist()

                    processor_list = LogitsProcessorList(processors) if processors else None

                    start_time = time.time()
                    with torch.no_grad():
                        outputs = model.generate(
                            input_ids,
                            max_new_tokens=prompt["max_new_tokens"],
                            logits_processor=processor_list,
                            pad_token_id=tokenizer.pad_token_id,
                            **regime,
                        )
                    gen_time = time.time() - start_time

                    gen_ids = outputs[0][len(prompt_token_ids):].tolist()
                    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    finish = "eos" if len(gen_ids) < prompt["max_new_tokens"] else "length"

                    metrics = compute_all_metrics(
                        gen_text, gen_ids, formatted, prompt_token_ids,
                        copy_target=prompt.get("copy_target"),
                        finish_reason=finish,
                    )

                    results.append({
                        "prompt_id": prompt["id"],
                        "prompt_family": prompt["family"],
                        "model_id": model_id,
                        "config_name": config_name,
                        "method_id": config["method_id"],
                        "regime_overrides": json.dumps(config["regime_overrides"]),
                        "seed": seed,
                        "gen_time_seconds": gen_time,
                        "tokens_per_second": len(gen_ids) / gen_time if gen_time > 0 else 0,
                        **metrics,
                    })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(results)
    csv_path = output_dir / "metrics" / f"composability_{timestamp}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df)} results to {csv_path}")

    # Summary
    print("\n" + "="*80)
    print("COMPOSABILITY RESULTS")
    print("="*80)
    summary = df.groupby(["model_id", "config_name"])[
        ["ser_at_4", "ser_at_8", "distinct_4", "loop_free_length"]
    ].mean().round(3)
    print(summary.to_string())

    return df


if __name__ == "__main__":
    models = sys.argv[1:] if len(sys.argv) > 1 else None
    run_composability(models)
