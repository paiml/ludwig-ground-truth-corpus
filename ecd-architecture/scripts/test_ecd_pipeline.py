#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test end-to-end ECD pipeline with loss computation.

Validates that the full Encoder-Combiner-Decoder pipeline produces
valid loss values for different target types.

Usage:
    uv run ecd-architecture/scripts/test_ecd_pipeline.py

References:
    - ECD Architecture Oracle: specs/ecd-architecture-oracle.md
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
# Loss Functions
# =============================================================================


def binary_cross_entropy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """BCE loss: -[y*log(p) + (1-y)*log(1-p)]."""
    eps = 1e-7
    p = np.clip(predictions, eps, 1 - eps)
    loss = -np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p))
    return float(loss)


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Cross-entropy loss from logits and one-hot targets."""
    # Softmax
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    eps = 1e-7
    p = np.clip(p, eps, 1 - eps)
    loss = -np.mean(np.sum(targets * np.log(p), axis=-1))
    return float(loss)


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean squared error loss."""
    return float(np.mean((predictions - targets) ** 2))


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


# =============================================================================
# Pipeline Tests
# =============================================================================


def test_loss_properties() -> list[TestResult]:
    """Test that losses have expected mathematical properties."""
    results = []
    rng = np.random.default_rng(42)

    # BCE loss non-negative
    predictions = sigmoid(rng.standard_normal((100, 1)).astype(np.float32))
    targets = rng.integers(0, 2, size=(100, 1)).astype(np.float32)
    loss = binary_cross_entropy(predictions, targets)
    results.append(
        TestResult(
            name="LOSS-001",
            passed=loss >= 0,
            message=f"BCE non-negative: {loss:.6f}",
        )
    )

    # BCE loss finite
    results.append(
        TestResult(
            name="LOSS-002",
            passed=np.isfinite(loss),
            message=f"BCE finite: {np.isfinite(loss)}",
        )
    )

    # CE loss non-negative
    logits = rng.standard_normal((100, 10)).astype(np.float32)
    targets_oh = np.zeros((100, 10), dtype=np.float32)
    for i in range(100):
        targets_oh[i, rng.integers(0, 10)] = 1.0
    loss = cross_entropy(logits, targets_oh)
    results.append(
        TestResult(
            name="LOSS-003",
            passed=loss >= 0,
            message=f"CE non-negative: {loss:.6f}",
        )
    )

    # MSE loss non-negative
    preds = rng.standard_normal((100, 1)).astype(np.float32)
    targets = rng.standard_normal((100, 1)).astype(np.float32)
    loss = mse_loss(preds, targets)
    results.append(
        TestResult(
            name="LOSS-004",
            passed=loss >= 0,
            message=f"MSE non-negative: {loss:.6f}",
        )
    )

    # Perfect prediction → zero MSE loss
    targets = rng.standard_normal((100, 1)).astype(np.float32)
    loss = mse_loss(targets, targets)
    results.append(
        TestResult(
            name="LOSS-005",
            passed=abs(loss) < 1e-10,
            message=f"Perfect MSE: {loss:.2e}",
        )
    )

    # Perfect binary → low BCE
    targets = np.array([[1.0], [0.0], [1.0], [0.0]], dtype=np.float32)
    preds = np.array([[0.999], [0.001], [0.999], [0.001]], dtype=np.float32)
    loss = binary_cross_entropy(preds, targets)
    results.append(
        TestResult(
            name="LOSS-006",
            passed=loss < 0.01,
            message=f"Near-perfect BCE: {loss:.6f}",
        )
    )

    return results


def test_pipeline_shapes() -> list[TestResult]:
    """Test full pipeline shape consistency for various configs."""
    results = []
    batch = 8
    rng = np.random.default_rng(42)

    # Pipeline 1: number → binary (regression → classification)
    encoder_out = rng.standard_normal((batch, 16)).astype(np.float32)
    W = rng.standard_normal((16, 1)).astype(np.float32)
    logits = encoder_out @ W
    predictions = sigmoid(logits)
    targets = rng.integers(0, 2, size=(batch, 1)).astype(np.float32)
    loss = binary_cross_entropy(predictions, targets)
    results.append(
        TestResult(
            name="PIPE-001",
            passed=predictions.shape == (batch, 1) and np.isfinite(loss),
            message=f"num→bin: shape={predictions.shape}, loss={loss:.4f}",
        )
    )

    # Pipeline 2: multi-feature → category
    enc1 = rng.standard_normal((batch, 8)).astype(np.float32)
    enc2 = rng.standard_normal((batch, 12)).astype(np.float32)
    combined = np.concatenate([enc1, enc2], axis=1)
    W = rng.standard_normal((20, 5)).astype(np.float32)
    logits = combined @ W
    targets_oh = np.zeros((batch, 5), dtype=np.float32)
    for i in range(batch):
        targets_oh[i, rng.integers(0, 5)] = 1.0
    loss = cross_entropy(logits, targets_oh)
    results.append(
        TestResult(
            name="PIPE-002",
            passed=logits.shape == (batch, 5) and np.isfinite(loss),
            message=f"multi→cat: shape={logits.shape}, loss={loss:.4f}",
        )
    )

    # Pipeline 3: number → number (regression)
    encoder_out = rng.standard_normal((batch, 32)).astype(np.float32)
    W = rng.standard_normal((32, 1)).astype(np.float32)
    predictions = encoder_out @ W
    targets = rng.standard_normal((batch, 1)).astype(np.float32)
    loss = mse_loss(predictions, targets)
    results.append(
        TestResult(
            name="PIPE-003",
            passed=predictions.shape == (batch, 1) and np.isfinite(loss),
            message=f"num→num: shape={predictions.shape}, loss={loss:.4f}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== ECD Pipeline Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Loss Properties", test_loss_properties),
        ("Pipeline Shapes", test_pipeline_shapes),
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
