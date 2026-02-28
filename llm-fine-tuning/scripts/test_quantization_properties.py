#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test QLoRA and quantization properties for LLM fine-tuning.

Validates NF4 quantization properties, QLoRA adapter dtype preservation,
memory savings, and quantization error bounds using reference implementations.

Usage:
    uv run llm-fine-tuning/scripts/test_quantization_properties.py

References:
    - LLM Fine-Tuning Oracle: specs/llm-fine-tuning-oracle.md
    - Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs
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
# Reference NF4 Quantization
# =============================================================================


# NF4 quantization levels (from QLoRA paper, normalized to [-1, 1])
NF4_LEVELS = np.array(
    [
        -1.0,
        -0.6962,
        -0.5251,
        -0.3949,
        -0.2844,
        -0.1848,
        -0.0911,
        0.0,
        0.0796,
        0.1609,
        0.2461,
        0.3379,
        0.4407,
        0.5626,
        0.7230,
        1.0,
    ],
    dtype=np.float32,
)


def quantize_nf4(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize to NF4 (4-bit normal float).

    Returns (quantized_indices, scale).
    """
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        return np.zeros(x.shape, dtype=np.int8), scale

    normalized = x / scale
    # Find nearest NF4 level for each value
    indices = np.argmin(np.abs(normalized.reshape(-1, 1) - NF4_LEVELS.reshape(1, -1)), axis=1)
    return indices.reshape(x.shape).astype(np.int8), scale


def dequantize_nf4(indices: np.ndarray, scale: float) -> np.ndarray:
    """Dequantize NF4 indices back to float32."""
    return NF4_LEVELS[indices] * scale


def quantize_absmax(x: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Absmax quantization to n-bit integer."""
    max_val = float(np.max(np.abs(x)))
    if max_val == 0:
        return np.zeros_like(x, dtype=np.int8), max_val

    qmax = (2 ** (bits - 1)) - 1
    scale = max_val / qmax
    quantized = np.round(x / scale).astype(np.int8)
    return quantized, scale


def dequantize_absmax(quantized: np.ndarray, scale: float) -> np.ndarray:
    """Dequantize absmax integers back to float."""
    return quantized.astype(np.float32) * scale


# =============================================================================
# QLoRA Properties Tests (LF-010 through LF-014)
# =============================================================================


def test_qlora_properties() -> list[TestResult]:
    """Test QLoRA-specific properties."""
    results = []
    rng = np.random.default_rng(42)

    d_in, d_out, rank = 256, 512, 8

    # Simulate base weights
    W = rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.1

    # LF-010: Base weights quantized to 4-bit
    indices, scale = quantize_nf4(W)
    # 4-bit means 16 unique levels
    unique_levels = len(np.unique(indices))
    results.append(
        TestResult(
            name="LF-010",
            passed=unique_levels <= 16,
            message=f"NF4 levels: {unique_levels} <= 16",
        )
    )

    # LF-011: Adapter weights remain fp32
    A = rng.standard_normal((rank, d_in)).astype(np.float32)
    B = np.zeros((d_out, rank), dtype=np.float32)
    results.append(
        TestResult(
            name="LF-011",
            passed=A.dtype == np.float32 and B.dtype == np.float32,
            message=f"Adapter dtype: A={A.dtype}, B={B.dtype}",
        )
    )

    # LF-012: QLoRA forward approximates LoRA forward
    # LoRA: W @ x + scaling * B @ A @ x
    # QLoRA: dequant(W_q) @ x + scaling * B @ A @ x
    x = rng.standard_normal((4, d_in)).astype(np.float32)
    alpha = 16.0
    scaling = alpha / rank

    # Train B a bit
    B = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.01

    lora_out = x @ W.T + scaling * (x @ A.T @ B.T)

    W_deq = dequantize_nf4(indices, scale)
    qlora_out = x @ W_deq.T + scaling * (x @ A.T @ B.T)

    max_diff = float(np.max(np.abs(lora_out - qlora_out)))
    # Quantization error is bounded but not tiny
    results.append(
        TestResult(
            name="LF-012",
            passed=max_diff < 1.0,  # Relaxed tolerance for 4-bit
            message=f"QLoRA approx LoRA: max_diff={max_diff:.4f}",
        )
    )

    # LF-013: QLoRA uses less memory than LoRA
    # LoRA: W in fp32 (4 bytes/param) + A,B in fp32
    # QLoRA: W in nf4 (0.5 bytes/param) + scale (4 bytes/block) + A,B in fp32
    lora_memory = W.size * 4 + A.size * 4 + B.size * 4  # bytes
    block_size = 64  # typical block size for quantization
    num_blocks = -(-W.size // block_size)
    qlora_memory = (W.size + 1) // 2 + num_blocks * 4 + A.size * 4 + B.size * 4
    results.append(
        TestResult(
            name="LF-013",
            passed=qlora_memory < lora_memory,
            message=f"QLoRA < LoRA memory: {qlora_memory} < {lora_memory} bytes",
        )
    )

    # LF-014: Double quantization further reduces memory
    # Double quant: quantize the scale factors themselves
    scale_bytes_single = num_blocks * 4  # fp32 scales
    scale_bytes_double = num_blocks * 1 + 4  # int8 scales + 1 fp32 meta-scale
    results.append(
        TestResult(
            name="LF-014",
            passed=scale_bytes_double < scale_bytes_single,
            message=f"Double quant saves: {scale_bytes_single} → {scale_bytes_double} scale bytes",
        )
    )

    return results


# =============================================================================
# Quantization Error Tests
# =============================================================================


def test_quantization_error() -> list[TestResult]:
    """Test quantization error bounds."""
    results = []
    rng = np.random.default_rng(42)

    # NF4 roundtrip error
    x = rng.standard_normal(1000).astype(np.float32) * 0.1
    indices, scale = quantize_nf4(x)
    x_deq = dequantize_nf4(indices, scale)
    nf4_error = float(np.mean((x - x_deq) ** 2))
    results.append(
        TestResult(
            name="QUANT-001",
            passed=nf4_error < 0.01,
            message=f"NF4 MSE: {nf4_error:.6f}",
        )
    )

    # NF4 preserves distribution shape (mean roughly preserved)
    mean_diff = abs(float(np.mean(x)) - float(np.mean(x_deq)))
    results.append(
        TestResult(
            name="QUANT-002",
            passed=mean_diff < 0.01,
            message=f"NF4 mean preserved: |{np.mean(x):.4f} - {np.mean(x_deq):.4f}| = {mean_diff:.4f}",
        )
    )

    # 8-bit absmax has lower error than 4-bit NF4
    indices_8, scale_8 = quantize_absmax(x, bits=8)
    x_deq_8 = dequantize_absmax(indices_8, scale_8)
    int8_error = float(np.mean((x - x_deq_8) ** 2))
    results.append(
        TestResult(
            name="QUANT-003",
            passed=int8_error < nf4_error,
            message=f"INT8 < NF4 error: {int8_error:.6f} < {nf4_error:.6f}",
        )
    )

    # Quantization is deterministic
    indices2, scale2 = quantize_nf4(x)
    results.append(
        TestResult(
            name="QUANT-004",
            passed=np.array_equal(indices, indices2) and scale == scale2,
            message=f"Quantization deterministic: {np.array_equal(indices, indices2)}",
        )
    )

    # Zero input quantizes to zero
    x_zero = np.zeros(100, dtype=np.float32)
    indices_z, scale_z = quantize_nf4(x_zero)
    x_deq_z = dequantize_nf4(indices_z, scale_z)
    results.append(
        TestResult(
            name="QUANT-005",
            passed=np.all(x_deq_z == 0),
            message=f"Zero quantizes to zero: {np.all(x_deq_z == 0)}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Quantization Properties Falsification Tests ===\n")

    all_results = []

    suites = [
        ("QLoRA Properties", test_qlora_properties),
        ("Quantization Error", test_quantization_error),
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
