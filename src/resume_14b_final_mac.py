"""Finish remaining 14B methods on Mac (placebo + practical_stack)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import ExperimentRunner, MODELS
from run_extended import EXTENDED_MODELS
from pathlib import Path
MODELS.update(EXTENDED_MODELS)

remaining = {
    "placebo_intervention_matched": [{"intervention_rate": 0.3, "mean_penalty": 1.0, "seed": 42}],
    "practical_tuned_stack": [{"repetition_penalty": 1.05}],
}

runner = ExperimentRunner(
    output_dir=str(Path.home() / "DRY" / "artifacts"),
    models=["qwen2.5-14b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(remaining.keys()),
)
results = runner.run_benchmark(remaining)
print(f"Done: {len(results)} generations")
