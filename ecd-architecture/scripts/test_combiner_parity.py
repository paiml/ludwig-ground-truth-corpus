#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test combiner output shapes and properties for Ludwig ECD architecture.

Validates that combiners (concat, tabnet, transformer, sequence, comparator)
produce correct output shapes and preserve batch dimensions using reference
implementations independent of Ludwig.

Usage:
    uv run ecd-architecture/scripts/test_combiner_parity.py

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
# Reference Combiner Implementations
# =============================================================================


def concat_combiner(inputs: list[np.ndarray]) -> np.ndarray:
    """Concatenate along feature dimension."""
    return np.concatenate(inputs, axis=1)


def projection_combiner(inputs: list[np.ndarray], output_dim: int, seed: int = 42) -> np.ndarray:
    """Project concatenated features to output_dim (simulates tabnet/transformer)."""
    combined = np.concatenate(inputs, axis=1)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((combined.shape[1], output_dim)).astype(np.float32)
    return (combined @ W).astype(np.float32)


def sequence_combiner(inputs: list[np.ndarray], hidden_dim: int, seed: int = 42) -> np.ndarray:
    """Process features sequentially through RNN-like projection."""
    rng = np.random.default_rng(seed)
    batch = inputs[0].shape[0]
    h = np.zeros((batch, hidden_dim), dtype=np.float32)
    for x in inputs:
        W = rng.standard_normal((x.shape[1], hidden_dim)).astype(np.float32)
        h = np.tanh(h + x @ W)
    return h


def comparator_combiner(entity1: np.ndarray, entity2: np.ndarray) -> np.ndarray:
    """Pairwise comparison: concat(entity1, entity2)."""
    return np.concatenate([entity1, entity2], axis=1)


# =============================================================================
# Reference Decoder Implementations
# =============================================================================


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along last axis."""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def binary_decoder(combined: np.ndarray, seed: int = 42) -> np.ndarray:
    """Binary decoder: linear → sigmoid."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((combined.shape[1], 1)).astype(np.float32)
    return sigmoid(combined @ W)


def category_decoder(combined: np.ndarray, num_classes: int, seed: int = 42) -> np.ndarray:
    """Category decoder: linear → softmax."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((combined.shape[1], num_classes)).astype(np.float32)
    return softmax(combined @ W)


def number_decoder(combined: np.ndarray, seed: int = 42) -> np.ndarray:
    """Number decoder: linear → unbounded."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((combined.shape[1], 1)).astype(np.float32)
    return (combined @ W).astype(np.float32)


# =============================================================================
# Combiner Shape Tests (EC-001 through EC-006)
# =============================================================================


def test_combiner_shapes() -> list[TestResult]:
    """Test combiner output shapes."""
    results = []
    batch = 8
    rng = np.random.default_rng(42)

    d1, d2, d3 = 16, 32, 24
    inputs = [
        rng.standard_normal((batch, d1)).astype(np.float32),
        rng.standard_normal((batch, d2)).astype(np.float32),
        rng.standard_normal((batch, d3)).astype(np.float32),
    ]

    # EC-001: concat → (batch, sum(d_i))
    out = concat_combiner(inputs)
    expected = (batch, d1 + d2 + d3)
    results.append(
        TestResult(
            name="EC-001",
            passed=out.shape == expected,
            message=f"concat: {out.shape} == {expected}",
        )
    )

    # EC-002: tabnet → (batch, output_dim)
    output_dim = 64
    out = projection_combiner(inputs, output_dim)
    expected = (batch, output_dim)
    results.append(
        TestResult(
            name="EC-002",
            passed=out.shape == expected,
            message=f"tabnet: {out.shape} == {expected}",
        )
    )

    # EC-003: transformer → (batch, output_dim)
    output_dim = 48
    out = projection_combiner(inputs, output_dim, seed=99)
    expected = (batch, output_dim)
    results.append(
        TestResult(
            name="EC-003",
            passed=out.shape == expected,
            message=f"transformer: {out.shape} == {expected}",
        )
    )

    # EC-004: sequence → (batch, hidden)
    hidden = 32
    out = sequence_combiner(inputs, hidden)
    expected = (batch, hidden)
    results.append(
        TestResult(
            name="EC-004",
            passed=out.shape == expected,
            message=f"sequence: {out.shape} == {expected}",
        )
    )

    # EC-005: comparator → (batch, 2*d)
    e1 = rng.standard_normal((batch, 20)).astype(np.float32)
    e2 = rng.standard_normal((batch, 20)).astype(np.float32)
    out = comparator_combiner(e1, e2)
    expected = (batch, 40)
    results.append(
        TestResult(
            name="EC-005",
            passed=out.shape == expected,
            message=f"comparator: {out.shape} == {expected}",
        )
    )

    # EC-006: tabtransformer (same as projection)
    output_dim = 56
    out = projection_combiner(inputs, output_dim, seed=77)
    expected = (batch, output_dim)
    results.append(
        TestResult(
            name="EC-006",
            passed=out.shape == expected,
            message=f"tabtransformer: {out.shape} == {expected}",
        )
    )

    return results


# =============================================================================
# Concat Properties (EC-010 through EC-013)
# =============================================================================


def test_concat_properties() -> list[TestResult]:
    """Test concat combiner mathematical properties."""
    results = []
    batch = 4
    rng = np.random.default_rng(42)

    d1, d2, d3 = 8, 12, 6
    x1 = rng.standard_normal((batch, d1)).astype(np.float32)
    x2 = rng.standard_normal((batch, d2)).astype(np.float32)
    x3 = rng.standard_normal((batch, d3)).astype(np.float32)

    # EC-010: Sum of input dims = output dim
    out = concat_combiner([x1, x2, x3])
    results.append(
        TestResult(
            name="EC-010",
            passed=out.shape[1] == d1 + d2 + d3,
            message=f"Sum dims: {out.shape[1]} == {d1 + d2 + d3}",
        )
    )

    # EC-011: Different ordering → different tensor (same info content)
    out_abc = concat_combiner([x1, x2, x3])
    out_bca = concat_combiner([x2, x3, x1])
    different = not np.array_equal(out_abc, out_bca)
    same_shape = out_abc.shape == out_bca.shape
    results.append(
        TestResult(
            name="EC-011",
            passed=different and same_shape,
            message=f"Order matters: diff={different}, same_shape={same_shape}",
        )
    )

    # EC-012: Single input = passthrough
    out = concat_combiner([x1])
    passed = np.array_equal(out, x1)
    results.append(
        TestResult(
            name="EC-012",
            passed=passed,
            message=f"Single input passthrough: {passed}",
        )
    )

    # EC-013: Feature slicing recovers inputs
    out = concat_combiner([x1, x2, x3])
    recovered_x1 = out[:, :d1]
    recovered_x2 = out[:, d1 : d1 + d2]
    recovered_x3 = out[:, d1 + d2 :]
    passed = (
        np.array_equal(recovered_x1, x1)
        and np.array_equal(recovered_x2, x2)
        and np.array_equal(recovered_x3, x3)
    )
    results.append(
        TestResult(
            name="EC-013",
            passed=passed,
            message=f"Feature slicing recovers: {passed}",
        )
    )

    return results


# =============================================================================
# Decoder-Target Compatibility (EC-020 through EC-023)
# =============================================================================


def test_decoder_target() -> list[TestResult]:
    """Test decoder output constraints match target type."""
    results = []
    batch = 8
    rng = np.random.default_rng(42)
    combined = rng.standard_normal((batch, 32)).astype(np.float32)

    # EC-020: binary → sigmoid in [0, 1]
    out = binary_decoder(combined)
    in_range = bool(np.all(out >= 0.0) and np.all(out <= 1.0))
    results.append(
        TestResult(
            name="EC-020",
            passed=in_range,
            message=f"binary [0,1]: min={np.min(out):.4f}, max={np.max(out):.4f}",
        )
    )

    # EC-021: category → softmax sums to 1.0
    num_classes = 10
    out = category_decoder(combined, num_classes)
    sums = np.sum(out, axis=-1)
    passed = bool(np.allclose(sums, 1.0, atol=1e-6))
    results.append(
        TestResult(
            name="EC-021",
            passed=passed,
            message=f"category sum=1: {sums[:3]}...",
        )
    )

    # EC-022: number → unbounded
    out = number_decoder(combined)
    has_positive = bool(np.any(out > 0))
    has_negative = bool(np.any(out < 0))
    results.append(
        TestResult(
            name="EC-022",
            passed=has_positive and has_negative,
            message=f"number unbounded: pos={has_positive}, neg={has_negative}",
        )
    )

    # EC-023: sequence → per-step logits (batch, seq_len, vocab)
    seq_len, vocab = 5, 100
    rng2 = np.random.default_rng(42)
    W = rng2.standard_normal((32, seq_len * vocab)).astype(np.float32)
    out = (combined @ W).reshape(batch, seq_len, vocab)
    results.append(
        TestResult(
            name="EC-023",
            passed=out.shape == (batch, seq_len, vocab),
            message=f"sequence logits: {out.shape}",
        )
    )

    return results


# =============================================================================
# Batch Dimension Preservation (EC-030 through EC-033)
# =============================================================================


def test_batch_preservation() -> list[TestResult]:
    """Test batch dimension preserved through pipeline stages."""
    results = []
    rng = np.random.default_rng(42)

    for test_id, batch in [("EC-030", 1), ("EC-031", 4), ("EC-032", 32), ("EC-033", 16)]:
        d1, d2 = 8, 12
        inputs = [
            rng.standard_normal((batch, d1)).astype(np.float32),
            rng.standard_normal((batch, d2)).astype(np.float32),
        ]

        # Encoder outputs → Combiner → Decoder
        combined = concat_combiner(inputs)
        output = binary_decoder(combined)

        passed = (
            inputs[0].shape[0] == batch and combined.shape[0] == batch and output.shape[0] == batch
        )
        stage_name = {
            "EC-030": "Encoder",
            "EC-031": "Combiner",
            "EC-032": "Decoder",
            "EC-033": "Full pipeline",
        }[test_id]
        results.append(
            TestResult(
                name=test_id,
                passed=passed,
                message=f"{stage_name} batch={batch}: preserved={passed}",
            )
        )

    return results


# =============================================================================
# End-to-End ECD (EC-040 through EC-044)
# =============================================================================


def test_end_to_end() -> list[TestResult]:
    """Test end-to-end ECD pipeline shape consistency."""
    results = []
    batch = 4
    rng = np.random.default_rng(42)

    # EC-040: Single input → single output
    x = rng.standard_normal((batch, 10)).astype(np.float32)
    combined = concat_combiner([x])
    out = binary_decoder(combined)
    results.append(
        TestResult(
            name="EC-040",
            passed=out.shape == (batch, 1),
            message=f"1→1: output shape={out.shape}",
        )
    )

    # EC-041: Multi input → single output
    inputs = [
        rng.standard_normal((batch, 8)).astype(np.float32),
        rng.standard_normal((batch, 12)).astype(np.float32),
        rng.standard_normal((batch, 6)).astype(np.float32),
    ]
    combined = concat_combiner(inputs)
    out = category_decoder(combined, num_classes=5)
    results.append(
        TestResult(
            name="EC-041",
            passed=out.shape == (batch, 5),
            message=f"3→1: output shape={out.shape}",
        )
    )

    # EC-042: Single input → multi output
    x = rng.standard_normal((batch, 20)).astype(np.float32)
    combined = concat_combiner([x])
    out_bin = binary_decoder(combined)
    out_num = number_decoder(combined, seed=99)
    passed = out_bin.shape == (batch, 1) and out_num.shape == (batch, 1)
    results.append(
        TestResult(
            name="EC-042",
            passed=passed,
            message=f"1→2: binary={out_bin.shape}, number={out_num.shape}",
        )
    )

    # EC-043: Multi input → multi output
    inputs = [
        rng.standard_normal((batch, 8)).astype(np.float32),
        rng.standard_normal((batch, 16)).astype(np.float32),
    ]
    combined = concat_combiner(inputs)
    out_cat = category_decoder(combined, num_classes=3)
    out_bin = binary_decoder(combined, seed=77)
    passed = out_cat.shape == (batch, 3) and out_bin.shape == (batch, 1)
    results.append(
        TestResult(
            name="EC-043",
            passed=passed,
            message=f"2→2: category={out_cat.shape}, binary={out_bin.shape}",
        )
    )

    # EC-044: Mixed feature types (number + category + text encoders)
    enc_number = rng.standard_normal((batch, 1)).astype(np.float32)
    enc_category = rng.standard_normal((batch, 16)).astype(np.float32)
    enc_text = rng.standard_normal((batch, 64)).astype(np.float32)
    combined = concat_combiner([enc_number, enc_category, enc_text])
    out = binary_decoder(combined)
    passed = combined.shape == (batch, 81) and out.shape == (batch, 1)
    results.append(
        TestResult(
            name="EC-044",
            passed=passed,
            message=f"Mixed: combined={combined.shape}, output={out.shape}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== ECD Architecture Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Combiner Shapes", test_combiner_shapes),
        ("Concat Properties", test_concat_properties),
        ("Decoder-Target Compatibility", test_decoder_target),
        ("Batch Preservation", test_batch_preservation),
        ("End-to-End ECD", test_end_to_end),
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
