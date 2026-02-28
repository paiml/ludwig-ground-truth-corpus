#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
#     "pyyaml>=6.0",
# ]
# ///
"""Run all Ludwig Ground Truth Corpus tests with aggregated results."""

import subprocess
import sys
from pathlib import Path


def main():
    """Run all test scripts and aggregate results."""
    scripts = [
        # Tier 1: Core Correctness
        "config-validation/scripts/test_config_validation.py",
        "feature-encoding/scripts/test_encoder_shapes.py",
        "data-preprocessing/scripts/test_preprocessing.py",
        "data-preprocessing/scripts/test_missing_values.py",
        # Tier 2: Pipeline Integrity
        "ecd-architecture/scripts/test_combiner_parity.py",
        "ecd-architecture/scripts/test_ecd_pipeline.py",
        "training-determinism/scripts/test_training_determinism.py",
        "serving-fidelity/scripts/test_serving_fidelity.py",
        "serving-fidelity/scripts/test_export_parity.py",
        # Tier 3: Advanced Features
        "llm-fine-tuning/scripts/test_lora_properties.py",
        "llm-fine-tuning/scripts/test_quantization_properties.py",
    ]

    total_passed = 0
    total_tests = 0
    all_passed = True

    print("=" * 60)
    print("Running all Ludwig Ground Truth Corpus tests")
    print("=" * 60)

    for script in scripts:
        path = Path(script)
        if not path.exists():
            print(f"\nSKIP: {script} (not found)")
            continue

        print(f"\n>>> {script}")
        result = subprocess.run(
            ["uv", "run", script],
            capture_output=True,
            text=True,
        )

        # Extract summary line
        for line in result.stdout.split("\n"):
            if "Summary:" in line:
                print(f"    {line.strip()}")
                # Parse "Summary: X/Y tests passed"
                parts = line.split()
                for part in parts:
                    if "/" in part:
                        try:
                            passed, total = part.split("/")
                            total_passed += int(passed)
                            total_tests += int(total)
                        except ValueError:
                            pass
                        break

        if result.returncode != 0:
            all_passed = False
            print(f"    FAILED (exit code {result.returncode})")
            if result.stderr:
                for line in result.stderr.strip().split("\n")[-3:]:
                    print(f"    stderr: {line}")

    print("\n" + "=" * 60)
    print(f"TOTAL: {total_passed}/{total_tests} tests passed")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
