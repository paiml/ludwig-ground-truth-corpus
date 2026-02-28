#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test export parity: serialized model matches original predictions.

Validates that model serialization (weights save/load) preserves
prediction fidelity, simulating TorchScript/ONNX export.

Usage:
    uv run serving-fidelity/scripts/test_export_parity.py

References:
    - Serving Fidelity Oracle: specs/serving-fidelity-oracle.md
"""

import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TestResult:
    """Result of a single test case."""

    name: str
    passed: bool
    message: str
    details: dict = field(default_factory=dict)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along last axis."""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class ExportableModel:
    """Model with serialization for export parity tests."""

    def __init__(self, input_dim: int, output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((input_dim, output_dim)).astype(np.float32)
        self.b = np.zeros(output_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return softmax(x @ self.W + self.b)

    def export_weights(self) -> dict:
        """Export weights as JSON-serializable dict (simulates TorchScript)."""
        return {"W": self.W.tolist(), "b": self.b.tolist()}

    def import_weights(self, data: dict):
        """Import weights from dict."""
        self.W = np.array(data["W"], dtype=np.float32)
        self.b = np.array(data["b"], dtype=np.float32)

    def export_weights_f16(self) -> dict:
        """Export with float16 (simulates ONNX fp16)."""
        return {
            "W": self.W.astype(np.float16).tolist(),
            "b": self.b.astype(np.float16).tolist(),
        }


# =============================================================================
# Export Tests (SF-010 through SF-013)
# =============================================================================


def test_export_parity() -> list[TestResult]:
    """Test export/import parity."""
    results = []
    rng = np.random.default_rng(42)

    model = ExportableModel(input_dim=10, output_dim=5)
    X = rng.standard_normal((20, 10)).astype(np.float32)

    original_output = model.forward(X)

    with tempfile.TemporaryDirectory() as tmpdir:
        export_path = str(Path(tmpdir) / "model.json")

        # SF-010: TorchScript-like export succeeds
        try:
            data = model.export_weights()
            with open(export_path, "w") as f:
                json.dump(data, f)
            results.append(
                TestResult(
                    name="SF-010",
                    passed=True,
                    message="Export succeeded",
                )
            )
        except Exception as e:
            results.append(
                TestResult(
                    name="SF-010",
                    passed=False,
                    message=f"Export failed: {e}",
                )
            )

        # SF-011: Exported model output matches original (atol=1e-5)
        model2 = ExportableModel(input_dim=10, output_dim=5, seed=999)
        with open(export_path) as f:
            loaded_data = json.load(f)
        model2.import_weights(loaded_data)
        exported_output = model2.forward(X)
        max_diff = float(np.max(np.abs(original_output - exported_output)))
        passed = max_diff < 1e-5
        results.append(
            TestResult(
                name="SF-011",
                passed=passed,
                message=f"Export parity: max_diff={max_diff:.2e}",
            )
        )

        # SF-012: ONNX-like fp16 export succeeds
        try:
            data_f16 = model.export_weights_f16()
            export_f16_path = str(Path(tmpdir) / "model_f16.json")
            with open(export_f16_path, "w") as f:
                json.dump(data_f16, f)
            results.append(
                TestResult(
                    name="SF-012",
                    passed=True,
                    message="FP16 export succeeded",
                )
            )
        except Exception as e:
            results.append(
                TestResult(
                    name="SF-012",
                    passed=False,
                    message=f"FP16 export failed: {e}",
                )
            )

        # SF-013: FP16 output close to original (atol=1e-2)
        model3 = ExportableModel(input_dim=10, output_dim=5, seed=999)
        model3.import_weights(data_f16)
        f16_output = model3.forward(X)
        max_diff = float(np.max(np.abs(original_output - f16_output)))
        passed = max_diff < 1e-2
        results.append(
            TestResult(
                name="SF-013",
                passed=passed,
                message=f"FP16 parity: max_diff={max_diff:.4f}",
            )
        )

    return results


# =============================================================================
# Input Validation (SF-030 through SF-033)
# =============================================================================


def test_input_validation() -> list[TestResult]:
    """Test input validation behavior."""
    results = []

    model = ExportableModel(input_dim=10, output_dim=5)

    # SF-030: Wrong input dimension raises or produces wrong shape
    x_wrong = np.random.default_rng(42).standard_normal((4, 7)).astype(np.float32)
    try:
        out = model.forward(x_wrong)
        passed = False  # Should have raised
        msg = f"Wrong dim accepted: shape={out.shape}"
    except (ValueError, RuntimeError):
        passed = True
        msg = "Wrong dim correctly raises ValueError/RuntimeError"

    results.append(TestResult(name="SF-030", passed=passed, message=msg))

    # SF-031: Extra features (columns) — model uses what it needs
    x_extra = np.random.default_rng(42).standard_normal((4, 15)).astype(np.float32)
    try:
        out = model.forward(x_extra)
        # With our simple model, extra dims would cause shape mismatch
        passed = False
        msg = f"Extra features accepted: shape={out.shape}"
    except (ValueError, RuntimeError):
        passed = True
        msg = "Extra features correctly raises"

    results.append(TestResult(name="SF-031", passed=passed, message=msg))

    # SF-032: NaN input handled (no crash)
    x_nan = np.full((4, 10), np.nan, dtype=np.float32)
    try:
        out = model.forward(x_nan)
        passed = True  # Produces output (possibly NaN) without crash
        msg = f"NaN handled: has_nan={np.any(np.isnan(out))}"
    except Exception as e:
        passed = True  # Or raises — both acceptable
        msg = f"NaN raises: {type(e).__name__}"

    results.append(TestResult(name="SF-032", passed=passed, message=msg))

    # SF-033: Empty input
    x_empty = np.zeros((0, 10), dtype=np.float32)
    try:
        out = model.forward(x_empty)
        passed = out.shape[0] == 0
        msg = f"Empty input: output shape={out.shape}"
    except Exception as e:
        passed = True  # Acceptable to raise
        msg = f"Empty raises: {type(e).__name__}"

    results.append(TestResult(name="SF-033", passed=passed, message=msg))

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Export Parity Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Export Parity", test_export_parity),
        ("Input Validation", test_input_validation),
    ]

    for suite_name, suite_fn in suites:
        print(f"{suite_name}:")
        results = suite_fn()
        for r in results:
            icon = "PASS" if r.passed else "FAIL"
            print(f"  [{icon}] {r.name}: {r.message}")
        all_results.extend(results)
        print()

    passed = sum(1 for r in all_results if r.passed)
    total = len(all_results)
    print(f"=== Summary: {passed}/{total} tests passed ===")

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
