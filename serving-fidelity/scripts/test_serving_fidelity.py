#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test serving fidelity: predict/eval parity, batch consistency.

Validates that model serving maintains numerical consistency across
invocation modes using reference implementations.

Usage:
    uv run serving-fidelity/scripts/test_serving_fidelity.py

References:
    - Serving Fidelity Oracle: specs/serving-fidelity-oracle.md
"""

import sys
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TestResult:
    """Result of a single test case."""

    name: str
    passed: bool
    message: str
    details: dict = field(default_factory=dict)


# =============================================================================
# Reference Model
# =============================================================================


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along last axis."""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class ReferenceModel:
    """Reference model for serving tests."""

    def __init__(self, input_dim: int, num_classes: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((input_dim, num_classes)).astype(np.float32)
        self.b = np.zeros(num_classes, dtype=np.float32)
        self.num_classes = num_classes

    def predict(self, x: np.ndarray) -> dict:
        """Predict: return probabilities and class predictions."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        logits = x @ self.W + self.b
        probs = softmax(logits)
        classes = np.argmax(probs, axis=-1)
        return {"probabilities": probs, "predictions": classes, "logits": logits}

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> dict:
        """Evaluate: predict + compute metrics."""
        result = self.predict(x)
        accuracy = float(np.mean(result["predictions"] == y))
        result["metrics"] = {"accuracy": accuracy}
        return result


class BinaryModel:
    """Binary classifier for serving tests."""

    def __init__(self, input_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((input_dim, 1)).astype(np.float32)
        self.b = np.zeros(1, dtype=np.float32)

    def predict(self, x: np.ndarray) -> dict:
        """Predict: return binary probabilities."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        logits = x @ self.W + self.b
        probs = sigmoid(logits)
        return {"probabilities": probs, "predictions": (probs > 0.5).astype(int)}


# =============================================================================
# Predict/Eval Parity (SF-001 through SF-003)
# =============================================================================


def test_predict_eval_parity() -> list[TestResult]:
    """Test predict() == eval() parity."""
    results = []
    rng = np.random.default_rng(42)

    model = ReferenceModel(input_dim=10, num_classes=5)
    X = rng.standard_normal((20, 10)).astype(np.float32)
    y = rng.integers(0, 5, size=20)

    # SF-001: predict() matches eval().predictions
    pred_result = model.predict(X)
    eval_result = model.evaluate(X, y)
    passed = np.array_equal(pred_result["predictions"], eval_result["predictions"])
    results.append(
        TestResult(
            name="SF-001",
            passed=passed,
            message=f"predict == eval predictions: {passed}",
        )
    )

    # SF-002: predict() deterministic
    result1 = model.predict(X)
    result2 = model.predict(X)
    passed = np.array_equal(result1["probabilities"], result2["probabilities"])
    results.append(
        TestResult(
            name="SF-002",
            passed=passed,
            message=f"predict deterministic: {passed}",
        )
    )

    # SF-003: predict(batch) == [predict(x) for x in batch]
    batch_probs = model.predict(X)["probabilities"]
    individual_probs = np.vstack([model.predict(X[i])["probabilities"] for i in range(len(X))])
    passed = np.allclose(batch_probs, individual_probs, atol=1e-5)
    results.append(
        TestResult(
            name="SF-003",
            passed=passed,
            message=f"batch == sequential: max_diff={np.max(np.abs(batch_probs - individual_probs)):.2e}",
        )
    )

    return results


# =============================================================================
# Batch Consistency (SF-020 through SF-022)
# =============================================================================


def test_batch_consistency() -> list[TestResult]:
    """Test batch size independence."""
    results = []
    rng = np.random.default_rng(42)

    model = ReferenceModel(input_dim=10, num_classes=5)
    x_single = rng.standard_normal((1, 10)).astype(np.float32)
    X_batch = np.vstack([x_single] * 8 + [rng.standard_normal((8, 10)).astype(np.float32)])

    # SF-020: batch=1 matches batch=N[0]
    out_single = model.predict(x_single)["probabilities"]
    out_batch = model.predict(X_batch)["probabilities"]
    passed = np.allclose(out_single[0], out_batch[0], atol=1e-5)
    results.append(
        TestResult(
            name="SF-020",
            passed=passed,
            message=f"batch=1 matches batch=N[0]: {passed}",
        )
    )

    # SF-021: Different batch sizes same result for same input
    X_4 = np.vstack([x_single] * 4)
    X_16 = np.vstack([x_single] * 16)
    out_4 = model.predict(X_4)["probabilities"]
    out_16 = model.predict(X_16)["probabilities"]
    passed = np.allclose(out_4[0], out_16[0], atol=1e-5)
    results.append(
        TestResult(
            name="SF-021",
            passed=passed,
            message=f"batch=4 == batch=16 for same input: {passed}",
        )
    )

    # SF-022: Changing other samples doesn't affect target sample
    X_a = np.vstack([x_single, rng.standard_normal((1, 10)).astype(np.float32)])
    X_b = np.vstack([x_single, rng.standard_normal((1, 10)).astype(np.float32) * 100])
    out_a = model.predict(X_a)["probabilities"][0]
    out_b = model.predict(X_b)["probabilities"][0]
    passed = np.allclose(out_a, out_b, atol=1e-5)
    results.append(
        TestResult(
            name="SF-022",
            passed=passed,
            message=f"Other samples don't affect target: {passed}",
        )
    )

    return results


# =============================================================================
# Output Format (SF-040 through SF-043)
# =============================================================================


def test_output_format() -> list[TestResult]:
    """Test output format constraints."""
    results = []
    rng = np.random.default_rng(42)

    # SF-040: Category probabilities sum to 1
    model = ReferenceModel(input_dim=10, num_classes=5)
    X = rng.standard_normal((20, 10)).astype(np.float32)
    probs = model.predict(X)["probabilities"]
    sums = np.sum(probs, axis=-1)
    passed = bool(np.allclose(sums, 1.0, atol=1e-6))
    results.append(
        TestResult(
            name="SF-040",
            passed=passed,
            message=f"Probs sum to 1: max_diff={np.max(np.abs(sums - 1.0)):.2e}",
        )
    )

    # SF-041: Binary output in [0, 1]
    bin_model = BinaryModel(input_dim=10)
    probs = bin_model.predict(X)["probabilities"]
    in_range = bool(np.all(probs >= 0) and np.all(probs <= 1))
    results.append(
        TestResult(
            name="SF-041",
            passed=in_range,
            message=f"Binary in [0,1]: min={np.min(probs):.4f}, max={np.max(probs):.4f}",
        )
    )

    # SF-042: Category predictions are valid indices
    preds = model.predict(X)["predictions"]
    valid = bool(np.all(preds >= 0) and np.all(preds < 5))
    results.append(
        TestResult(
            name="SF-042",
            passed=valid,
            message=f"Valid class indices: {valid} (range [0, 4])",
        )
    )

    # SF-043: Number predictions finite
    out = model.predict(X)["logits"]
    finite = bool(np.all(np.isfinite(out)))
    results.append(
        TestResult(
            name="SF-043",
            passed=finite,
            message=f"Logits finite: {finite}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Serving Fidelity Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Predict/Eval Parity", test_predict_eval_parity),
        ("Batch Consistency", test_batch_consistency),
        ("Output Format", test_output_format),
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
