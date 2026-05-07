"""
Single-entry-point script for the DRY benchmark.
Handles: model download, pilot run, full benchmark, and analysis.

Usage:
    python run_all.py pilot       # Quick validation run
    python run_all.py full        # Full benchmark
    python run_all.py analysis    # Generate tables and figures from results
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import run_pilot, run_full_benchmark, ExperimentRunner, MODELS
from analysis import run_full_analysis


def download_models():
    """Pre-download all models to HF cache."""
    from huggingface_hub import snapshot_download
    for model_id, info in MODELS.items():
        print(f"Downloading {info['name']}...")
        try:
            snapshot_download(info["name"])
            print(f"  OK: {info['name']}")
        except Exception as e:
            print(f"  FAILED: {info['name']}: {e}")


def smoke_test():
    """Quick smoke test: 1 prompt, 1 model, all methods."""
    print("Running smoke test...")
    runner = ExperimentRunner(
        output_dir="C:/DRY/artifacts",
        models=["qwen2.5-1.5b"],
        regimes=["regime_a"],
        templates=["chatml_style"],
        seeds=[42],
        split="dev",
        methods=["none", "dry", "repetition_penalty"],
        max_prompts_per_family=1,
    )
    results = runner.run_benchmark({
        "none": [{}],
        "repetition_penalty": [{"repetition_penalty": 1.10}],
        "dry": [{"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"}],
    })
    print(f"\nSmoke test complete: {len(results)} generations")
    # Print quick comparison
    for r in results:
        if "error" not in r:
            print(f"  {r['method_id']:25s} | SER@4={r.get('ser_at_4', 'N/A'):>6} | D4={r.get('distinct_4', 'N/A'):>6} | MMSL={r.get('mmsl', 'N/A'):>4} | tps={r.get('tokens_per_second', 0):.1f}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"

    if mode == "download":
        download_models()
    elif mode == "smoke":
        smoke_test()
    elif mode == "pilot":
        run_pilot()
    elif mode == "full":
        run_full_benchmark()
    elif mode == "analysis":
        run_full_analysis()
    else:
        print(f"Unknown mode: {mode}")
        print("Usage: python run_all.py [download|smoke|pilot|full|analysis]")


if __name__ == "__main__":
    main()
