"""Run 14B experiment on Mac (MPS). Picks up remaining methods."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner, MODELS
from run_extended import EXTENDED_MODELS
from pathlib import Path

MODELS.update(EXTENDED_MODELS)

# All methods — we have checkpoints from lain for none/rep_penalty/presence_penalty
# but those were on a different machine, so let's just run everything fresh on Mac.
# That gives us a clean single-machine result set.
all_methods = {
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

output_dir = str(Path.home() / "DRY" / "artifacts")

runner = ExperimentRunner(
    output_dir=output_dir,
    models=["qwen2.5-14b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(all_methods.keys()),
)
results = runner.run_benchmark(all_methods)
print(f"\n14B Mac experiment complete: {len(results)} generations")
