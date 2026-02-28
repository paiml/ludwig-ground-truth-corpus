#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test LoRA (Low-Rank Adaptation) mathematical properties.

Validates LoRA decomposition shapes, initialization, merging math,
parameter count reduction, and adapter targeting using reference
implementations independent of Ludwig.

Usage:
    uv run llm-fine-tuning/scripts/test_lora_properties.py

References:
    - LLM Fine-Tuning Oracle: specs/llm-fine-tuning-oracle.md
    - Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models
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
# Reference LoRA Implementation
# =============================================================================


class LoRALayer:
    """Reference LoRA adapter layer."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int,
        alpha: float = 1.0,
        seed: int = 42,
    ):
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        rng = np.random.default_rng(seed)

        # Base weight (pretrained, frozen)
        self.W = rng.standard_normal((d_out, d_in)).astype(np.float32)

        # LoRA matrices
        # A: initialized randomly (Kaiming-like)
        self.A = rng.standard_normal((rank, d_in)).astype(np.float32) * np.sqrt(2.0 / d_in)
        # B: initialized to zero (so initial delta_W = 0)
        self.B = np.zeros((d_out, rank), dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward: W*x + scaling * B*A*x."""
        base = x @ self.W.T
        lora = x @ self.A.T @ self.B.T * self.scaling
        return base + lora

    def merge(self) -> np.ndarray:
        """Return merged weight: W + scaling * B @ A."""
        return self.W + self.scaling * (self.B @ self.A)

    def trainable_params(self) -> int:
        """Count trainable parameters (A + B)."""
        return self.A.size + self.B.size

    def total_params(self) -> int:
        """Count total parameters (W + A + B)."""
        return self.W.size + self.trainable_params()


class LoRAModel:
    """Model with multiple LoRA-adapted layers."""

    def __init__(
        self,
        dims: list[tuple[int, int]],
        rank: int,
        alpha: float,
        target_modules: list[str] | None = None,
        seed: int = 42,
    ):
        self.layers: dict[str, LoRALayer] = {}
        layer_names = [f"layer_{i}" for i in range(len(dims))]

        if target_modules is None:
            target_modules = layer_names

        for i, (d_in, d_out) in enumerate(dims):
            name = layer_names[i]
            self.layers[name] = LoRALayer(d_in, d_out, rank, alpha, seed=seed + i)
            if name not in target_modules:
                # No LoRA adapter — freeze A and B
                self.layers[name].A = np.zeros((rank, d_in), dtype=np.float32)
                self.layers[name].B = np.zeros((d_out, rank), dtype=np.float32)

        self.target_modules = set(target_modules)

    def total_base_params(self) -> int:
        """Count base model parameters."""
        return sum(layer.W.size for layer in self.layers.values())

    def total_trainable_params(self) -> int:
        """Count trainable (adapter) parameters."""
        return sum(
            layer.trainable_params()
            for name, layer in self.layers.items()
            if name in self.target_modules
        )


# =============================================================================
# LoRA Property Tests (LF-001 through LF-008)
# =============================================================================


def test_lora_properties() -> list[TestResult]:
    """Test LoRA mathematical properties."""
    results = []

    d_in, d_out, rank = 512, 768, 8
    alpha = 16.0

    # LF-001: LoRA rank reduces params → r*(d_in + d_out) per layer
    layer = LoRALayer(d_in, d_out, rank, alpha)
    expected_trainable = rank * (d_in + d_out)
    results.append(
        TestResult(
            name="LF-001",
            passed=layer.trainable_params() == expected_trainable,
            message=f"Trainable params: {layer.trainable_params()} == r*(d_in+d_out) = {expected_trainable}",
        )
    )

    # LF-002: LoRA A matrix shape = (r, d_in)
    results.append(
        TestResult(
            name="LF-002",
            passed=layer.A.shape == (rank, d_in),
            message=f"A shape: {layer.A.shape} == ({rank}, {d_in})",
        )
    )

    # LF-003: LoRA B matrix shape = (d_out, r)
    results.append(
        TestResult(
            name="LF-003",
            passed=layer.B.shape == (d_out, rank),
            message=f"B shape: {layer.B.shape} == ({d_out}, {rank})",
        )
    )

    # LF-004: LoRA B initialized to zero
    results.append(
        TestResult(
            name="LF-004",
            passed=np.all(layer.B == 0),
            message=f"B is zero: {np.all(layer.B == 0)}",
        )
    )

    # LF-005: LoRA A initialized non-zero (random)
    results.append(
        TestResult(
            name="LF-005",
            passed=not np.all(layer.A == 0),
            message=f"A is non-zero: {not np.all(layer.A == 0)}",
        )
    )

    # LF-006: LoRA alpha scaling correct = alpha/r
    expected_scaling = alpha / rank
    results.append(
        TestResult(
            name="LF-006",
            passed=abs(layer.scaling - expected_scaling) < 1e-10,
            message=f"Scaling: {layer.scaling} == alpha/r = {expected_scaling}",
        )
    )

    # LF-007: Merged LoRA = W + (alpha/r) * B * A
    # After training (set B to non-zero)
    rng = np.random.default_rng(99)
    layer.B = rng.standard_normal((d_out, rank)).astype(np.float32)
    merged = layer.merge()
    expected_merged = layer.W + (alpha / rank) * (layer.B @ layer.A)
    passed = np.allclose(merged, expected_merged, atol=1e-5)
    results.append(
        TestResult(
            name="LF-007",
            passed=passed,
            message=f"Merge parity: max_diff={np.max(np.abs(merged - expected_merged)):.2e}",
        )
    )

    # LF-008: Total trainable < 5% of base
    model = LoRAModel(
        dims=[(768, 768)] * 12,  # 12 attention layers
        rank=8,
        alpha=16.0,
    )
    base = model.total_base_params()
    trainable = model.total_trainable_params()
    fraction = trainable / base
    results.append(
        TestResult(
            name="LF-008",
            passed=fraction < 0.05,
            message=f"Trainable fraction: {fraction:.4f} ({trainable}/{base}) < 5%",
        )
    )

    return results


# =============================================================================
# Adapter Shape Tests (LF-020 through LF-024)
# =============================================================================


def test_adapter_shapes() -> list[TestResult]:
    """Test adapter targeting and shape constraints."""
    results = []

    # Model with 4 layers, only adapt layers 0 and 2 (simulating Q, V attention)
    dims = [(768, 768), (768, 3072), (3072, 768), (768, 768)]
    target = ["layer_0", "layer_3"]
    model = LoRAModel(dims=dims, rank=8, alpha=16.0, target_modules=target)

    # LF-020: Adapter applied to target layer 0 (attention Q)
    layer_0 = model.layers["layer_0"]
    has_adapter = not np.all(layer_0.A == 0)
    results.append(
        TestResult(
            name="LF-020",
            passed=has_adapter,
            message=f"Layer 0 has adapter: {has_adapter}",
        )
    )

    # LF-021: Adapter applied to target layer 3 (attention V)
    layer_3 = model.layers["layer_3"]
    has_adapter = not np.all(layer_3.A == 0)
    results.append(
        TestResult(
            name="LF-021",
            passed=has_adapter,
            message=f"Layer 3 has adapter: {has_adapter}",
        )
    )

    # LF-022: Non-target layer 1 has no adapter
    layer_1 = model.layers["layer_1"]
    no_adapter = np.all(layer_1.A == 0) and np.all(layer_1.B == 0)
    results.append(
        TestResult(
            name="LF-022",
            passed=no_adapter,
            message=f"Layer 1 no adapter: {no_adapter}",
        )
    )

    # LF-023: Non-target layer 2 has no adapter
    layer_2 = model.layers["layer_2"]
    no_adapter = np.all(layer_2.A == 0) and np.all(layer_2.B == 0)
    results.append(
        TestResult(
            name="LF-023",
            passed=no_adapter,
            message=f"Layer 2 no adapter: {no_adapter}",
        )
    )

    # LF-024: Only target modules counted in trainable params
    trainable = model.total_trainable_params()
    expected = 8 * (768 + 768) * 2  # 2 target layers, rank=8
    results.append(
        TestResult(
            name="LF-024",
            passed=trainable == expected,
            message=f"Trainable only targets: {trainable} == {expected}",
        )
    )

    return results


# =============================================================================
# Fine-Tuning Effect Tests (LF-030 through LF-032)
# =============================================================================


def test_finetuning_effects() -> list[TestResult]:
    """Test fine-tuning effect properties."""
    results = []

    d_in, d_out, rank = 64, 64, 4
    rng = np.random.default_rng(42)

    # LF-030: Initial delta_W is zero (B=0)
    layer = LoRALayer(d_in, d_out, rank, alpha=8.0)
    delta_W = layer.scaling * (layer.B @ layer.A)
    results.append(
        TestResult(
            name="LF-030",
            passed=np.all(delta_W == 0),
            message=f"Initial delta_W zero: {np.all(delta_W == 0)}",
        )
    )

    # LF-031: After training B, base W unchanged
    w_before = layer.W.copy()
    # Simulate gradient update on B
    layer.B = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.01
    results.append(
        TestResult(
            name="LF-031",
            passed=np.array_equal(layer.W, w_before),
            message=f"Base W frozen: {np.array_equal(layer.W, w_before)}",
        )
    )

    # LF-032: Forward output changes after adapter update
    x = rng.standard_normal((4, d_in)).astype(np.float32)
    layer_fresh = LoRALayer(d_in, d_out, rank, alpha=8.0, seed=42)
    out_before = layer_fresh.forward(x)
    layer_fresh.B = rng.standard_normal((d_out, rank)).astype(np.float32)
    out_after = layer_fresh.forward(x)
    different = not np.array_equal(out_before, out_after)
    results.append(
        TestResult(
            name="LF-032",
            passed=different,
            message=f"Output changes after update: {different}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== LoRA Properties Falsification Tests ===\n")

    all_results = []

    suites = [
        ("LoRA Properties", test_lora_properties),
        ("Adapter Shapes", test_adapter_shapes),
        ("Fine-Tuning Effects", test_finetuning_effects),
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
