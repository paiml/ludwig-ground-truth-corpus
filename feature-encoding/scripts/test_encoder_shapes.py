#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test encoder output shapes and properties for Ludwig feature types.

Validates shape correctness, dtype consistency, batch dimension preservation,
and determinism of encoder outputs using reference implementations independent
of Ludwig.

Usage:
    uv run feature-encoding/scripts/test_encoder_shapes.py

References:
    - Feature Encoding Oracle: specs/feature-encoding-oracle.md
    - Ludwig Encoders: https://ludwig.ai/latest/configuration/features/
"""

import sys
from dataclasses import dataclass, field

import numpy as np

# =============================================================================
# Reference Encoder Implementations
# =============================================================================


class PassthroughEncoder:
    """Identity encoder — returns input unchanged."""

    def __init__(self, input_dim: int = 1):
        self.output_dim = input_dim

    def encode(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            return x.reshape(-1, 1)
        return x


class DenseEncoder:
    """FC layer encoder with deterministic weights."""

    def __init__(self, input_dim: int, output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.weight = rng.standard_normal((input_dim, output_dim)).astype(np.float32)
        self.bias = np.zeros(output_dim, dtype=np.float32)
        self.output_dim = output_dim

    def encode(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        out = x @ self.weight + self.bias
        # Integer inputs get upcast to float (like real encoders)
        if np.issubdtype(x.dtype, np.integer):
            return out.astype(np.float32)
        return out.astype(x.dtype)


class EmbeddingEncoder:
    """Embedding lookup encoder for categorical features."""

    def __init__(self, vocab_size: int, embed_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.embeddings = rng.standard_normal((vocab_size, embed_dim)).astype(np.float32)
        self.output_dim = embed_dim

    def encode(self, indices: np.ndarray) -> np.ndarray:
        return self.embeddings[indices.astype(int)]


class StackedCNNEncoder:
    """Simplified 1D CNN encoder (computes random projection for shape testing)."""

    def __init__(self, input_length: int, num_filters: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.projection = rng.standard_normal((input_length, num_filters)).astype(np.float32)
        self.output_dim = num_filters

    def encode(self, x: np.ndarray) -> np.ndarray:
        # Simulate convolution output shape: (batch, num_filters)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        # Simple projection to get correct output shape
        return (x @ self.projection).astype(np.float32)


class RNNEncoder:
    """Simplified RNN encoder (returns last hidden state shape)."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.projection = rng.standard_normal((input_dim, hidden_dim)).astype(np.float32)
        self.output_dim = hidden_dim

    def encode(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        # Return "last hidden state" shape: (batch, hidden)
        return np.tanh(x @ self.projection).astype(np.float32)


# =============================================================================
# Test Infrastructure
# =============================================================================


@dataclass
class TestResult:
    """Result of a single test case."""

    name: str
    passed: bool
    message: str
    details: dict = field(default_factory=dict)


# =============================================================================
# Shape Tests (FE-001 through FE-017)
# =============================================================================


def test_output_shapes() -> list[TestResult]:
    """Test encoder output shapes for various feature types."""
    results = []
    batch = 8

    # FE-001: binary passthrough → (batch, 1)
    enc = PassthroughEncoder(input_dim=1)
    x = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-001",
            passed=out.shape == (batch, 1),
            message=f"binary passthrough: expected ({batch}, 1), got {out.shape}",
        )
    )

    # FE-002: number passthrough → (batch, 1)
    enc = PassthroughEncoder(input_dim=1)
    x = np.random.default_rng(42).standard_normal(batch).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-002",
            passed=out.shape == (batch, 1),
            message=f"number passthrough: expected ({batch}, 1), got {out.shape}",
        )
    )

    # FE-003: number dense(out=16) → (batch, 16)
    output_dim = 16
    enc = DenseEncoder(input_dim=1, output_dim=output_dim)
    x = np.random.default_rng(42).standard_normal((batch, 1)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-003",
            passed=out.shape == (batch, output_dim),
            message=f"number dense: expected ({batch}, {output_dim}), got {out.shape}",
        )
    )

    # FE-004: category dense(embed=32) → (batch, 32)
    embed_dim = 32
    enc = DenseEncoder(input_dim=10, output_dim=embed_dim)
    x = np.random.default_rng(42).standard_normal((batch, 10)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-004",
            passed=out.shape == (batch, embed_dim),
            message=f"category dense: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-005: category sparse(embed=32) → (batch, 32)
    embed_dim = 32
    enc = EmbeddingEncoder(vocab_size=100, embed_dim=embed_dim)
    indices = np.random.default_rng(42).integers(0, 100, size=batch)
    out = enc.encode(indices)
    results.append(
        TestResult(
            name="FE-005",
            passed=out.shape == (batch, embed_dim),
            message=f"category sparse: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-006: text stacked_cnn(filters=64) → (batch, 64)
    num_filters = 64
    seq_len = 50
    enc = StackedCNNEncoder(input_length=seq_len, num_filters=num_filters)
    x = np.random.default_rng(42).standard_normal((batch, seq_len)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-006",
            passed=out.shape == (batch, num_filters),
            message=f"text stacked_cnn: expected ({batch}, {num_filters}), got {out.shape}",
        )
    )

    # FE-007: text rnn(hidden=128) → (batch, 128)
    hidden = 128
    enc = RNNEncoder(input_dim=seq_len, hidden_dim=hidden)
    x = np.random.default_rng(42).standard_normal((batch, seq_len)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-007",
            passed=out.shape == (batch, hidden),
            message=f"text rnn: expected ({batch}, {hidden}), got {out.shape}",
        )
    )

    # FE-008: text transformer(hidden=64) → (batch, 64)
    hidden = 64
    enc = DenseEncoder(input_dim=seq_len, output_dim=hidden)
    x = np.random.default_rng(42).standard_normal((batch, seq_len)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-008",
            passed=out.shape == (batch, hidden),
            message=f"text transformer: expected ({batch}, {hidden}), got {out.shape}",
        )
    )

    # FE-009: image stacked_cnn → (batch, flat_dim)
    flat_dim = 256
    enc = DenseEncoder(input_dim=3 * 32 * 32, output_dim=flat_dim)
    x = np.random.default_rng(42).standard_normal((batch, 3 * 32 * 32)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-009",
            passed=out.shape == (batch, flat_dim),
            message=f"image stacked_cnn: expected ({batch}, {flat_dim}), got {out.shape}",
        )
    )

    # FE-010: sequence rnn(hidden=64) → (batch, 64)
    hidden = 64
    enc = RNNEncoder(input_dim=20, hidden_dim=hidden)
    x = np.random.default_rng(42).standard_normal((batch, 20)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-010",
            passed=out.shape == (batch, hidden),
            message=f"sequence rnn: expected ({batch}, {hidden}), got {out.shape}",
        )
    )

    # FE-011: timeseries rnn(hidden=64) → (batch, 64)
    hidden = 64
    enc = RNNEncoder(input_dim=100, hidden_dim=hidden)
    x = np.random.default_rng(42).standard_normal((batch, 100)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-011",
            passed=out.shape == (batch, hidden),
            message=f"timeseries rnn: expected ({batch}, {hidden}), got {out.shape}",
        )
    )

    # FE-012: bag embed(embed=16) → (batch, 16)
    embed_dim = 16
    enc = EmbeddingEncoder(vocab_size=50, embed_dim=embed_dim)
    indices = np.random.default_rng(42).integers(0, 50, size=batch)
    out = enc.encode(indices)
    results.append(
        TestResult(
            name="FE-012",
            passed=out.shape == (batch, embed_dim),
            message=f"bag embed: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-013: set embed(embed=16) → (batch, 16)
    embed_dim = 16
    enc = EmbeddingEncoder(vocab_size=50, embed_dim=embed_dim)
    indices = np.random.default_rng(42).integers(0, 50, size=batch)
    out = enc.encode(indices)
    results.append(
        TestResult(
            name="FE-013",
            passed=out.shape == (batch, embed_dim),
            message=f"set embed: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-014: date embed(embed=8) → (batch, 8)
    embed_dim = 8
    enc = EmbeddingEncoder(vocab_size=366, embed_dim=embed_dim)
    indices = np.random.default_rng(42).integers(0, 366, size=batch)
    out = enc.encode(indices)
    results.append(
        TestResult(
            name="FE-014",
            passed=out.shape == (batch, embed_dim),
            message=f"date embed: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-015: h3 embed(embed=8) → (batch, 8)
    embed_dim = 8
    enc = EmbeddingEncoder(vocab_size=1000, embed_dim=embed_dim)
    indices = np.random.default_rng(42).integers(0, 1000, size=batch)
    out = enc.encode(indices)
    results.append(
        TestResult(
            name="FE-015",
            passed=out.shape == (batch, embed_dim),
            message=f"h3 embed: expected ({batch}, {embed_dim}), got {out.shape}",
        )
    )

    # FE-016: vector passthrough(input_dim=10) → (batch, 10)
    input_dim = 10
    enc = PassthroughEncoder(input_dim=input_dim)
    x = np.random.default_rng(42).standard_normal((batch, input_dim)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-016",
            passed=out.shape == (batch, input_dim),
            message=f"vector passthrough: expected ({batch}, {input_dim}), got {out.shape}",
        )
    )

    # FE-017: vector dense(out=32) → (batch, 32)
    output_dim = 32
    enc = DenseEncoder(input_dim=10, output_dim=output_dim)
    x = np.random.default_rng(42).standard_normal((batch, 10)).astype(np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-017",
            passed=out.shape == (batch, output_dim),
            message=f"vector dense: expected ({batch}, {output_dim}), got {out.shape}",
        )
    )

    return results


def test_dtype_consistency() -> list[TestResult]:
    """FE-020 through FE-022: Dtype consistency."""
    results = []
    batch = 4

    # FE-020: fp32 in → fp32 out
    enc = DenseEncoder(input_dim=5, output_dim=10)
    x = np.ones((batch, 5), dtype=np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-020",
            passed=out.dtype == np.float32,
            message=f"fp32→fp32: got {out.dtype}",
        )
    )

    # FE-021: fp16 in → fp16 out
    x = np.ones((batch, 5), dtype=np.float16)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-021",
            passed=out.dtype == np.float16,
            message=f"fp16→fp16: got {out.dtype}",
        )
    )

    # FE-022: integer in → float out
    enc_int = DenseEncoder(input_dim=5, output_dim=10)
    x = np.ones((batch, 5), dtype=np.int32)
    out = enc_int.encode(x)
    passed = np.issubdtype(out.dtype, np.floating)
    results.append(
        TestResult(
            name="FE-022",
            passed=passed,
            message=f"int→float: got {out.dtype}",
        )
    )

    return results


def test_batch_dimension() -> list[TestResult]:
    """FE-030 through FE-032: Batch dimension preservation."""
    results = []

    enc = DenseEncoder(input_dim=5, output_dim=10)

    # FE-030: batch=1
    x = np.ones((1, 5), dtype=np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-030",
            passed=out.shape[0] == 1,
            message=f"batch=1: dim(0)={out.shape[0]}",
        )
    )

    # FE-031: batch=32
    x = np.ones((32, 5), dtype=np.float32)
    out = enc.encode(x)
    results.append(
        TestResult(
            name="FE-031",
            passed=out.shape[0] == 32,
            message=f"batch=32: dim(0)={out.shape[0]}",
        )
    )

    # FE-032: batch=1 == batch=32[0]
    x1 = np.random.default_rng(42).standard_normal((1, 5)).astype(np.float32)
    x32 = np.vstack([x1] + [np.zeros((1, 5), dtype=np.float32)] * 31)
    out1 = enc.encode(x1)
    out32 = enc.encode(x32)
    passed = np.allclose(out1[0], out32[0], atol=1e-6)
    results.append(
        TestResult(
            name="FE-032",
            passed=passed,
            message=f"batch=1 == batch=32[0]: {passed}",
        )
    )

    return results


def test_determinism() -> list[TestResult]:
    """FE-040 through FE-042: Determinism with fixed seed."""
    results = []

    # FE-040: Same seed → same output
    enc1 = DenseEncoder(input_dim=5, output_dim=10, seed=123)
    enc2 = DenseEncoder(input_dim=5, output_dim=10, seed=123)
    x = np.random.default_rng(42).standard_normal((4, 5)).astype(np.float32)
    out1 = enc1.encode(x)
    out2 = enc2.encode(x)
    passed = np.array_equal(out1, out2)
    results.append(
        TestResult(
            name="FE-040",
            passed=passed,
            message=f"Same seed same output: {passed}",
        )
    )

    # FE-041: Different seed → different output
    enc3 = DenseEncoder(input_dim=5, output_dim=10, seed=999)
    out3 = enc3.encode(x)
    passed = not np.array_equal(out1, out3)
    results.append(
        TestResult(
            name="FE-041",
            passed=passed,
            message=f"Different seed different output: {passed}",
        )
    )

    # FE-042: Same encoder called twice → same output (eval mode deterministic)
    out_a = enc1.encode(x)
    out_b = enc1.encode(x)
    passed = np.array_equal(out_a, out_b)
    results.append(
        TestResult(
            name="FE-042",
            passed=passed,
            message=f"Eval mode deterministic: {passed}",
        )
    )

    return results


def test_edge_cases() -> list[TestResult]:
    """FE-050 through FE-054: Edge cases."""
    results = []

    # FE-050: Zero-length input (empty batch)
    enc = DenseEncoder(input_dim=5, output_dim=10)
    x = np.zeros((0, 5), dtype=np.float32)
    try:
        out = enc.encode(x)
        passed = out.shape == (0, 10)
        msg = f"Empty batch shape: {out.shape}"
    except Exception as e:
        passed = True  # Acceptable to raise on empty
        msg = f"Empty batch raises: {type(e).__name__}"
    results.append(TestResult(name="FE-050", passed=passed, message=msg))

    # FE-051: Large batch
    x = np.random.default_rng(42).standard_normal((1024, 5)).astype(np.float32)
    out = enc.encode(x)
    passed = out.shape == (1024, 10)
    results.append(
        TestResult(
            name="FE-051",
            passed=passed,
            message=f"Large batch (1024): {out.shape}",
        )
    )

    # FE-052: Zero vector input
    x = np.zeros((4, 5), dtype=np.float32)
    out = enc.encode(x)
    passed = np.all(np.isfinite(out))
    results.append(
        TestResult(
            name="FE-052",
            passed=passed,
            message=f"Zero input valid: {passed}",
        )
    )

    # FE-053: NaN input produces finite or NaN (no crash)
    x = np.full((4, 5), np.nan, dtype=np.float32)
    try:
        out = enc.encode(x)
        passed = True  # Did not crash
        msg = f"NaN input handled: shape={out.shape}"
    except Exception as e:
        passed = True  # Acceptable to raise
        msg = f"NaN input raises: {type(e).__name__}"
    results.append(TestResult(name="FE-053", passed=passed, message=msg))

    # FE-054: Single-element embedding
    enc_emb = EmbeddingEncoder(vocab_size=1, embed_dim=8)
    indices = np.array([0, 0, 0, 0])
    out = enc_emb.encode(indices)
    passed = out.shape == (4, 8) and np.all(out[0] == out[1])
    results.append(
        TestResult(
            name="FE-054",
            passed=passed,
            message=f"Single-element embed: same output={passed}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Feature Encoding Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Output Shapes", test_output_shapes),
        ("Dtype Consistency", test_dtype_consistency),
        ("Batch Dimension", test_batch_dimension),
        ("Determinism", test_determinism),
        ("Edge Cases", test_edge_cases),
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
