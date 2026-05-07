"""Run DRY ablation grid on Qwen2.5-7B (for the 5090)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import ExperimentRunner

ablation_methods = {
    "none": [{}],
    "dry": [
        {"dry_multiplier": 0.4, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.6, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 2.0, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.5, "dry_allowed_length": 2, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 3, "dry_sequence_breakers": "default"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 4, "dry_sequence_breakers": "default"},
        # Breaker ablation
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "none"},
        {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "expanded_chat_aware"},
    ],
    "repetition_penalty": [
        {"repetition_penalty": v} for v in [1.02, 1.05, 1.10, 1.15, 1.20, 1.30]
    ],
    "no_repeat_ngram": [
        {"no_repeat_ngram_size": v} for v in [4, 5, 6, 8, 10]
    ],
}

output_dir = "C:/Users/" + os.environ.get("USERNAME", "lain") + "/DRY/artifacts"

runner = ExperimentRunner(
    output_dir=output_dir,
    models=["qwen2.5-7b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(ablation_methods.keys()),
)
print("=== 7B Ablation on 5090 ===")
runner.run_benchmark(ablation_methods)
print("=== DONE ===")
