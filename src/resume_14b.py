"""Resume the 14B experiment, skipping already-completed generations."""
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner, MODELS
from run_extended import EXTENDED_MODELS

MODELS.update(EXTENDED_MODELS)

# Methods still needed (none, rep_penalty, presence_penalty already done)
# frequency_penalty partially done but runner will redo — that's fine, it's fast
remaining_methods = {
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

if sys.platform == "win32":
    output_dir = "C:/Users/" + os.environ.get("USERNAME", "lain") + "/DRY/artifacts"
else:
    output_dir = str(Path.home() / "DRY" / "artifacts")

runner = ExperimentRunner(
    output_dir=output_dir,
    models=["qwen2.5-14b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(remaining_methods.keys()),
)
results = runner.run_benchmark(remaining_methods)
print(f"\nResume complete: {len(results)} generations")
