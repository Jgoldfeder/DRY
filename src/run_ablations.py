"""Run DRY ablation grid + expanded baselines on Mia's 3090.

Fills gaps: more DRY configs, more baseline sweep points, Pareto frontier data.
Uses smaller models that fit comfortably in 24GB.
"""
import sys
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)) if os.path.dirname(os.path.abspath(__file__)) else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner

# Extended DRY ablation + fuller baseline sweep
ablation_methods = {
    "none": [{}],
    # DRY ablation grid: 6 configs covering multiplier, base, allowed_length
    "dry": [
        {"dry_multiplier": 0.4, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.6, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 2.0, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.5, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 4, "dry_sequence_breakers": "default"},
    ],
    # Fuller repetition penalty sweep for Pareto frontier
    "repetition_penalty": [
        {"repetition_penalty": v} for v in [1.02, 1.05, 1.15, 1.30]
    ],
    # Fuller presence/frequency for Pareto frontier
    "presence_penalty": [
        {"presence_penalty": v} for v in [0.10, 0.25, 0.75, 1.00, 1.50]
    ],
    "frequency_penalty": [
        {"frequency_penalty": v} for v in [0.10, 0.25, 0.75, 1.00]
    ],
    # More ngram sizes
    "no_repeat_ngram": [
        {"no_repeat_ngram_size": v} for v in [4, 5, 8, 10]
    ],
    # Practical stack variants
    "practical_tuned_stack": [
        {"repetition_penalty": 1.05},
        {"repetition_penalty": 1.10},
    ],
}

# Run on smaller models (fit in 24GB) with both regimes
runner = ExperimentRunner(
    output_dir="C:/Users/" + os.environ.get("USERNAME", os.environ.get("USER", "user")) + "/DRY/artifacts",
    models=["qwen2.5-1.5b", "llama3.2-3b"],
    regimes=["regime_a", "regime_b"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(ablation_methods.keys()),
)
print("=== DRY Ablation + Extended Baselines ===")
runner.run_benchmark(ablation_methods)
print("=== DONE ===")
