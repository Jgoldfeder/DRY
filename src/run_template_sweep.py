"""
Template sweep experiment for the DRY paper.

Sweeps over chat templates (plain_completion, llama_instruct, speaker_label)
to measure how formatting affects repetition metrics. The chatml_style runs
are already done in the main benchmark.

Matrix:
  6 methods × 2 models × 3 templates × 2 seeds × 170 prompts ≈ 12,240 gens
  At ~8s/gen on RTX 5090: ~27 hours (faster due to GPU)
"""

from runner import ExperimentRunner

# Focused method set: one best operating point per method class.
# Matches the logic in run_full_benchmark() but tighter — we want
# template effects to be legible, not confounded by param variation.
TEMPLATE_SWEEP_METHODS = {
    # Baseline: no intervention
    "none": [{}],

    # Token-level penalties
    "repetition_penalty": [
        {"repetition_penalty": 1.10},
    ],

    # n-gram blocking
    "no_repeat_ngram": [
        {"no_repeat_ngram_size": 6},
    ],

    # DRY — canonical operating point from pilot
    "dry": [
        {
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_sequence_breakers": "default",
        },
    ],

    # Placebo: random intervention matched for rate, mean penalty = 1
    "placebo_intervention_matched": [
        {"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42},
    ],

    # Practical stack: best single-point from pilot
    "practical_tuned_stack": [
        {"repetition_penalty": 1.05},
    ],
}

# Skip chatml_style — already covered by main benchmark runs
SWEEP_TEMPLATES = ["plain_completion", "llama_instruct", "speaker_label"]

SWEEP_MODELS = ["qwen2.5-1.5b", "llama3.2-3b"]

SWEEP_SEEDS = [42, 123]


def run_template_sweep():
    """Run the template sweep experiment."""
    runner = ExperimentRunner(
        output_dir="C:/DRY/artifacts",
        models=SWEEP_MODELS,
        regimes=["regime_a"],
        templates=SWEEP_TEMPLATES,
        seeds=SWEEP_SEEDS,
        split="test",
        methods=list(TEMPLATE_SWEEP_METHODS.keys()),
    )

    total = (
        len(TEMPLATE_SWEEP_METHODS)       # 6 method configs (1 each)
        * len(SWEEP_MODELS)               # 2
        * len(SWEEP_TEMPLATES)            # 3
        * len(SWEEP_SEEDS)                # 2
        * len(runner.prompts)             # ~170
    )
    print(f"\nTemplate Sweep Experiment")
    print(f"  Templates : {SWEEP_TEMPLATES}")
    print(f"  Models    : {SWEEP_MODELS}")
    print(f"  Seeds     : {SWEEP_SEEDS}")
    print(f"  Methods   : {list(TEMPLATE_SWEEP_METHODS.keys())}")
    print(f"  Prompts   : {len(runner.prompts)} (test split)")
    print(f"  Expected  : ~{total:,} generations")
    print()

    return runner.run_benchmark(TEMPLATE_SWEEP_METHODS)


if __name__ == "__main__":
    run_template_sweep()
