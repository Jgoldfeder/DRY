"""Run DRY ablation grid on Qwen2.5-14B (5090 only - needs 32GB)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import ExperimentRunner, MODELS
from run_extended import EXTENDED_MODELS
MODELS.update(EXTENDED_MODELS)

ablation_methods = {
    "none": [{}],
    "dry": [
        {"dry_multiplier": 0.4, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.6, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 1.0, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 2.0, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "none"},
    ],
}

output_dir = "C:/Users/" + os.environ.get("USERNAME", "lain") + "/DRY/artifacts"

runner = ExperimentRunner(
    output_dir=output_dir,
    models=["qwen2.5-14b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(ablation_methods.keys()),
)
print("=== 14B DRY Ablation ===")
runner.run_benchmark(ablation_methods)
print("=== DONE ===")
