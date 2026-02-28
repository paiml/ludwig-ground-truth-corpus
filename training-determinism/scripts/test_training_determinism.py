#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test training determinism and loss/gradient properties.

Validates seed-based reproducibility, loss monotonicity, learning rate
effects, gradient properties, and checkpoint fidelity using a reference
training loop independent of Ludwig.

Usage:
    uv run training-determinism/scripts/test_training_determinism.py

References:
    - Training Determinism Oracle: specs/training-determinism-oracle.md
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


# =============================================================================
# Reference Training Loop
# =============================================================================


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


class SimpleModel:
    """Minimal linear model for testing training properties."""

    def __init__(self, input_dim: int, output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((input_dim, output_dim)).astype(np.float32) * 0.01
        self.b = np.zeros(output_dim, dtype=np.float32)
        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Linear forward pass."""
        return x @ self.W + self.b

    def compute_loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute MSE loss and gradients."""
        pred = self.forward(x)
        diff = pred - y
        loss = float(np.mean(diff**2))
        batch = x.shape[0]
        self.grad_W = (2.0 / batch) * (x.T @ diff)
        self.grad_b = (2.0 / batch) * np.sum(diff, axis=0)
        return loss

    def step(self, lr: float):
        """SGD update step."""
        self.W -= lr * self.grad_W
        self.b -= lr * self.grad_b

    def get_weights(self) -> dict:
        """Return copy of model weights."""
        return {"W": self.W.copy(), "b": self.b.copy()}

    def set_weights(self, weights: dict):
        """Restore model weights."""
        self.W = weights["W"].copy()
        self.b = weights["b"].copy()

    def save(self, path: str):
        """Save weights to JSON-compatible format."""
        data = {"W": self.W.tolist(), "b": self.b.tolist()}
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        """Load weights from JSON."""
        with open(path) as f:
            data = json.load(f)
        self.W = np.array(data["W"], dtype=np.float32)
        self.b = np.array(data["b"], dtype=np.float32)


def generate_data(
    n: int, input_dim: int, output_dim: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic regression data."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, input_dim)).astype(np.float32)
    true_W = rng.standard_normal((input_dim, output_dim)).astype(np.float32)
    y = X @ true_W + rng.standard_normal((n, output_dim)).astype(np.float32) * 0.1
    return X, y


# =============================================================================
# Seed Determinism Tests (TD-001 through TD-005)
# =============================================================================


def test_seed_determinism() -> list[TestResult]:
    """Test seed-based reproducibility."""
    results = []
    X, y = generate_data(100, 5, 1)

    # TD-001: Same seed → same init weights
    m1 = SimpleModel(5, 1, seed=123)
    m2 = SimpleModel(5, 1, seed=123)
    passed = np.array_equal(m1.W, m2.W) and np.array_equal(m1.b, m2.b)
    results.append(
        TestResult(name="TD-001", passed=passed, message=f"Same seed same init: {passed}")
    )

    # TD-002: Same seed → same loss curve
    losses1 = []
    losses2 = []
    m1 = SimpleModel(5, 1, seed=123)
    m2 = SimpleModel(5, 1, seed=123)
    for _ in range(10):
        losses1.append(m1.compute_loss_and_grads(X, y))
        m1.step(0.01)
        losses2.append(m2.compute_loss_and_grads(X, y))
        m2.step(0.01)
    passed = np.allclose(losses1, losses2, atol=1e-5)
    results.append(
        TestResult(
            name="TD-002",
            passed=passed,
            message=f"Same loss curve: max_diff={max(abs(a - b) for a, b in zip(losses1, losses2, strict=True)):.2e}",
        )
    )

    # TD-003: Same seed → same final weights
    passed = np.allclose(m1.W, m2.W, atol=1e-5) and np.allclose(m1.b, m2.b, atol=1e-5)
    results.append(
        TestResult(
            name="TD-003",
            passed=passed,
            message=f"Same final weights: {passed}",
        )
    )

    # TD-004: Different seed → different weights
    m3 = SimpleModel(5, 1, seed=999)
    for _ in range(10):
        m3.compute_loss_and_grads(X, y)
        m3.step(0.01)
    different = not np.array_equal(m1.W, m3.W)
    results.append(
        TestResult(
            name="TD-004",
            passed=different,
            message=f"Different seed different weights: {different}",
        )
    )

    # TD-005: Seed controls data shuffle
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    idx1 = rng1.permutation(100)
    idx2 = rng2.permutation(100)
    passed = np.array_equal(idx1, idx2)
    results.append(
        TestResult(
            name="TD-005",
            passed=passed,
            message=f"Seed controls shuffle: {passed}",
        )
    )

    return results


# =============================================================================
# Loss Property Tests (TD-010 through TD-014)
# =============================================================================


def test_loss_properties() -> list[TestResult]:
    """Test loss properties during training."""
    results = []
    X, y = generate_data(200, 5, 1, seed=42)

    # TD-010: Loss decreases first 10 steps
    model = SimpleModel(5, 1, seed=42)
    losses = []
    for _ in range(10):
        loss = model.compute_loss_and_grads(X, y)
        losses.append(loss)
        model.step(0.001)  # Conservative LR
    decreasing = all(losses[i] >= losses[i + 1] for i in range(len(losses) - 1))
    results.append(
        TestResult(
            name="TD-010",
            passed=decreasing,
            message=f"Loss decreasing: {losses[0]:.4f} → {losses[-1]:.4f}",
        )
    )

    # TD-011: Loss finite (no NaN/Inf)
    all_finite = all(np.isfinite(loss_val) for loss_val in losses)
    results.append(
        TestResult(
            name="TD-011",
            passed=all_finite,
            message=f"All losses finite: {all_finite}",
        )
    )

    # TD-012: BCE-like loss non-negative
    passed = all(loss_val >= 0 for loss_val in losses)
    results.append(
        TestResult(
            name="TD-012",
            passed=passed,
            message=f"All losses non-negative: {passed}",
        )
    )

    # TD-013: MSE loss non-negative (same as above for our model)
    results.append(
        TestResult(
            name="TD-013",
            passed=losses[-1] >= 0,
            message=f"MSE non-negative: {losses[-1]:.6f}",
        )
    )

    # TD-014: Loss bounded for bounded input
    model = SimpleModel(5, 1, seed=42)
    X_bounded = np.clip(X, -1, 1)
    y_bounded = np.clip(y, -1, 1)
    loss = model.compute_loss_and_grads(X_bounded, y_bounded)
    results.append(
        TestResult(
            name="TD-014",
            passed=np.isfinite(loss) and loss < 100,
            message=f"Bounded input loss: {loss:.4f}",
        )
    )

    return results


# =============================================================================
# Learning Rate Tests (TD-020 through TD-022)
# =============================================================================


def test_lr_effects() -> list[TestResult]:
    """Test learning rate effects on training."""
    results = []
    X, y = generate_data(100, 5, 1)

    # TD-020: LR=0 → no weight change
    model = SimpleModel(5, 1, seed=42)
    w_before = model.get_weights()
    model.compute_loss_and_grads(X, y)
    model.step(lr=0.0)
    w_after = model.get_weights()
    passed = np.array_equal(w_before["W"], w_after["W"])
    results.append(
        TestResult(
            name="TD-020",
            passed=passed,
            message=f"LR=0 no change: {passed}",
        )
    )

    # TD-021: Higher LR → larger weight updates
    model_low = SimpleModel(5, 1, seed=42)
    model_high = SimpleModel(5, 1, seed=42)
    w_init = model_low.get_weights()

    model_low.compute_loss_and_grads(X, y)
    model_low.step(lr=0.001)
    delta_low = np.linalg.norm(model_low.W - w_init["W"])

    model_high.compute_loss_and_grads(X, y)
    model_high.step(lr=0.01)
    delta_high = np.linalg.norm(model_high.W - w_init["W"])

    passed = delta_high > delta_low
    results.append(
        TestResult(
            name="TD-021",
            passed=passed,
            message=f"Higher LR larger update: {delta_high:.6f} > {delta_low:.6f}",
        )
    )

    # TD-022: LR schedule decays
    lr_init = 0.1
    decay = 0.9
    lrs = [lr_init * (decay**i) for i in range(10)]
    monotonic = all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))
    results.append(
        TestResult(
            name="TD-022",
            passed=monotonic,
            message=f"LR schedule decays: {lrs[0]:.4f} → {lrs[-1]:.4f}",
        )
    )

    return results


# =============================================================================
# Gradient Tests (TD-030 through TD-032)
# =============================================================================


def test_gradient_properties() -> list[TestResult]:
    """Test gradient properties."""
    results = []
    X, y = generate_data(50, 5, 1)

    # TD-030: Gradients finite
    model = SimpleModel(5, 1, seed=42)
    model.compute_loss_and_grads(X, y)
    w_finite = bool(np.all(np.isfinite(model.grad_W)))
    b_finite = bool(np.all(np.isfinite(model.grad_b)))
    results.append(
        TestResult(
            name="TD-030",
            passed=w_finite and b_finite,
            message=f"Gradients finite: W={w_finite}, b={b_finite}",
        )
    )

    # TD-031: Zero loss → zero gradients
    model = SimpleModel(5, 1, seed=42)
    y_perfect = model.forward(X)  # predictions == targets
    loss = model.compute_loss_and_grads(X, y_perfect)
    w_zero = bool(np.allclose(model.grad_W, 0, atol=1e-6))
    b_zero = bool(np.allclose(model.grad_b, 0, atol=1e-6))
    results.append(
        TestResult(
            name="TD-031",
            passed=w_zero and b_zero and abs(loss) < 1e-10,
            message=f"Zero loss zero grads: loss={loss:.2e}, W_grad≈0={w_zero}",
        )
    )

    # TD-032: Frozen params (LR=0) → weights unchanged
    model = SimpleModel(5, 1, seed=42)
    w_before = model.W.copy()
    model.compute_loss_and_grads(X, y)
    model.step(lr=0.0)
    passed = np.array_equal(model.W, w_before)
    results.append(
        TestResult(
            name="TD-032",
            passed=passed,
            message=f"Frozen params unchanged: {passed}",
        )
    )

    return results


# =============================================================================
# Checkpoint Tests (TD-040 through TD-043)
# =============================================================================


def test_checkpoint_fidelity() -> list[TestResult]:
    """Test checkpoint save/load fidelity."""
    results = []
    X, y = generate_data(50, 5, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = str(Path(tmpdir) / "checkpoint.json")

        # TD-040: Save + load = same weights
        model = SimpleModel(5, 1, seed=42)
        for _ in range(5):
            model.compute_loss_and_grads(X, y)
            model.step(0.01)
        w_original = model.get_weights()
        model.save(ckpt_path)

        model2 = SimpleModel(5, 1, seed=999)  # Different init
        model2.load(ckpt_path)
        w_loaded = model2.get_weights()
        passed = np.array_equal(w_original["W"], w_loaded["W"])
        results.append(
            TestResult(
                name="TD-040",
                passed=passed,
                message=f"Save/load weights: {passed}",
            )
        )

        # TD-041: Loaded model produces same forward output
        out_original = model.forward(X)
        out_loaded = model2.forward(X)
        passed = np.array_equal(out_original, out_loaded)
        results.append(
            TestResult(
                name="TD-041",
                passed=passed,
                message=f"Same forward output: {passed}",
            )
        )

        # TD-042: Resume training = continuous
        model.compute_loss_and_grads(X, y)
        model.step(0.01)
        loss_continued = model.compute_loss_and_grads(X, y)

        model2.compute_loss_and_grads(X, y)
        model2.step(0.01)
        loss_resumed = model2.compute_loss_and_grads(X, y)

        passed = abs(loss_continued - loss_resumed) < 1e-5
        results.append(
            TestResult(
                name="TD-042",
                passed=passed,
                message=f"Resume parity: |{loss_continued:.6f} - {loss_resumed:.6f}| < 1e-5",
            )
        )

        # TD-043: Checkpoint file exists
        passed = Path(ckpt_path).exists()
        results.append(
            TestResult(
                name="TD-043",
                passed=passed,
                message=f"Checkpoint exists: {passed}",
            )
        )

    return results


# =============================================================================
# Epoch/Step Counting (TD-050 through TD-052)
# =============================================================================


def test_epoch_step_counting() -> list[TestResult]:
    """Test epoch and step counting correctness."""
    results = []

    n_samples = 100
    batch_size = 32

    # TD-050: 1 epoch = full dataset pass
    steps_per_epoch = -(-n_samples // batch_size)  # ceil division
    total_seen = steps_per_epoch * batch_size  # May exceed n due to last batch
    passed = total_seen >= n_samples
    results.append(
        TestResult(
            name="TD-050",
            passed=passed,
            message=f"1 epoch covers dataset: {total_seen} >= {n_samples}",
        )
    )

    # TD-051: steps_per_epoch = ceil(N/batch)
    expected = -(-n_samples // batch_size)
    results.append(
        TestResult(
            name="TD-051",
            passed=steps_per_epoch == expected,
            message=f"steps_per_epoch: {steps_per_epoch} == ceil({n_samples}/{batch_size}) = {expected}",
        )
    )

    # TD-052: total_steps = epochs * steps_per_epoch
    epochs = 5
    total_steps = epochs * steps_per_epoch
    expected_total = 5 * expected
    results.append(
        TestResult(
            name="TD-052",
            passed=total_steps == expected_total,
            message=f"total_steps: {total_steps} == {epochs}*{expected} = {expected_total}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Training Determinism Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Seed Determinism", test_seed_determinism),
        ("Loss Properties", test_loss_properties),
        ("Learning Rate Effects", test_lr_effects),
        ("Gradient Properties", test_gradient_properties),
        ("Checkpoint Fidelity", test_checkpoint_fidelity),
        ("Epoch/Step Counting", test_epoch_step_counting),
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
