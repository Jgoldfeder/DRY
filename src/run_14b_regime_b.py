"""Run 14B DRY + baseline under regime B on Mac for cross-regime validation."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import ExperimentRunner, MODELS
from run_extended import EXTENDED_MODELS
from pathlib import Path
MODELS.update(EXTENDED_MODELS)

methods = {
    "none": [{}],
    "dry": [{"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"}],
    "repetition_penalty": [{"repetition_penalty": 1.10}],
}

runner = ExperimentRunner(
    output_dir=str(Path.home() / "DRY" / "artifacts"),
    models=["qwen2.5-14b"],
    regimes=["regime_b"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(methods.keys()),
)
results = runner.run_benchmark(methods)
print(f"Done: {len(results)} generations")
