"""Run Regime B + third seed across all models on Allen's 5090.

Regime B: temp=0.8, top_p=0.95, top_k=40
Seeds: 42, 123, 7 (adds seed 7 for 3-seed coverage on regime_a too)
This fills the biggest gap: proving DRY's gains are robust across decoding setups.
"""
import sys
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)) if os.path.dirname(os.path.abspath(__file__)) else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner

methods = {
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

# Phase 1: Regime B with seeds 42, 123
runner = ExperimentRunner(
    output_dir="C:/DRY/artifacts",
    models=["qwen2.5-1.5b", "qwen2.5-7b", "llama3.2-3b"],
    regimes=["regime_b"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(methods.keys()),
)
print("=== Phase 1: Regime B (seeds 42, 123) ===")
runner.run_benchmark(methods)

# Phase 2: Regime A with seed 7 (third seed for statistical robustness)
runner2 = ExperimentRunner(
    output_dir="C:/DRY/artifacts",
    models=["qwen2.5-1.5b", "qwen2.5-7b", "llama3.2-3b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[7],
    split="test",
    methods=list(methods.keys()),
)
print("=== Phase 2: Regime A seed=7 (third seed) ===")
runner2.run_benchmark(methods)

print("=== ALL DONE ===")
