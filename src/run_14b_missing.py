"""Run ONLY the 3 missing 14B methods: presence_penalty, frequency_penalty, no_repeat_ngram.

These are needed for the paper's Table 8 (14B appendix).
We already have: dry, none, repetition_penalty, placebo, practical_tuned_stack.
"""
import sys
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)) if os.path.dirname(os.path.abspath(__file__)) else ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import ExperimentRunner, MODELS

MODELS["qwen2.5-14b"] = {
    "name": "unsloth/Qwen2.5-14B-Instruct",
    "scale_bucket": "14B-15B",
    "tokenizer_family": "qwen",
}

# Only the 3 methods missing from our 14B data
missing_methods = {
    "presence_penalty": [{"presence_penalty": 0.50}],
    "frequency_penalty": [{"frequency_penalty": 0.50}],
    "no_repeat_ngram": [{"no_repeat_ngram_size": 6}],
}

if sys.platform == "win32":
    output_dir = "C:/Users/" + os.environ.get("USERNAME", "user") + "/DRY/artifacts"
else:
    from pathlib import Path
    output_dir = str(Path.home() / "DRY" / "artifacts")

print(f"Output dir: {output_dir}")
print(f"Methods to run: {list(missing_methods.keys())}")
print(f"Model: qwen2.5-14b")
print(f"Seeds: [42, 123]")
print(f"Split: test")
print(flush=True)

runner = ExperimentRunner(
    output_dir=output_dir,
    models=["qwen2.5-14b"],
    regimes=["regime_a"],
    templates=["chatml_style"],
    seeds=[42, 123],
    split="test",
    methods=list(missing_methods.keys()),
)
results = runner.run_benchmark(missing_methods)
print(f"\n14B missing methods complete: {len(results)} generations")
