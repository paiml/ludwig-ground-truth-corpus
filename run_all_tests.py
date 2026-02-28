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

SCRIPTS = [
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


def parse_summary_counts(line: str) -> tuple[int, int] | None:
    """Extract passed/total counts from a summary line like 'Summary: X/Y tests passed'."""
    for part in line.split():
        if "/" not in part:
            continue
        left, _, right = part.partition("/")
        if left.isdigit() and right.isdigit():
            return int(left), int(right)
    return None


def run_script(script: str) -> tuple[int, int, bool]:
    """Run a single test script and return (passed, total, success)."""
    path = Path(script)
    if not path.exists():
        print(f"\nSKIP: {script} (not found)")
        return 0, 0, True

    print(f"\n>>> {script}")
    result = subprocess.run(["uv", "run", script], capture_output=True, text=True)

    passed, total = 0, 0
    for line in result.stdout.split("\n"):
        if "Summary:" not in line:
            continue
        print(f"    {line.strip()}")
        counts = parse_summary_counts(line)
        if counts:
            passed, total = counts
        break

    if result.returncode != 0:
        print(f"    FAILED (exit code {result.returncode})")
        if result.stderr:
            for err_line in result.stderr.strip().split("\n")[-3:]:
                print(f"    stderr: {err_line}")
        return passed, total, False

    return passed, total, True


def main() -> int:
    """Run all test scripts and aggregate results."""
    print("=" * 60)
    print("Running all Ludwig Ground Truth Corpus tests")
    print("=" * 60)

    total_passed = 0
    total_tests = 0
    all_passed = True

    for script in SCRIPTS:
        passed, total, success = run_script(script)
        total_passed += passed
        total_tests += total
        if not success:
            all_passed = False

    print("\n" + "=" * 60)
    print(f"TOTAL: {total_passed}/{total_tests} tests passed")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
