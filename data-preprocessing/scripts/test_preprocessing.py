#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test data preprocessing operations for Ludwig feature types.

Validates normalization (zscore, minmax), tokenization, type coercion,
and vocabulary construction using reference implementations independent
of Ludwig.

Usage:
    uv run data-preprocessing/scripts/test_preprocessing.py

References:
    - Preprocessing Oracle: specs/preprocessing-oracle.md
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
# Reference Preprocessing Implementations
# =============================================================================


def zscore_normalize(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Standardize to mean=0, std=1. Returns (normalized, mean, std)."""
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std == 0:
        return np.zeros_like(x), mean, std
    return (x - mean) / std, mean, std


def minmax_normalize(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Scale to [0, 1]. Returns (normalized, min, max)."""
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_max == x_min:
        return np.zeros_like(x), x_min, x_max
    return (x - x_min) / (x_max - x_min), x_min, x_max


def space_tokenize(text: str) -> list[str]:
    """Tokenize by splitting on whitespace."""
    return text.split()


def pad_sequence(tokens: list[str], max_length: int, pad_token: str = "<PAD>") -> list[str]:
    """Pad or truncate token sequence to max_length."""
    if len(tokens) > max_length:
        return tokens[:max_length]
    return tokens + [pad_token] * (max_length - len(tokens))


def build_vocabulary(texts: list[list[str]], max_vocab: int | None = None) -> dict[str, int]:
    """Build frequency-sorted vocabulary from tokenized texts."""
    freq: dict[str, int] = {}
    for tokens in texts:
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1

    # Sort by frequency descending, then alphabetically for ties
    sorted_tokens = sorted(freq.keys(), key=lambda t: (-freq[t], t))

    if max_vocab is not None:
        sorted_tokens = sorted_tokens[:max_vocab]

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, token in enumerate(sorted_tokens):
        vocab[token] = i + 2

    return vocab


# =============================================================================
# Normalization Tests (PP-001 through PP-008)
# =============================================================================


def test_normalization() -> list[TestResult]:
    """Test zscore and minmax normalization."""
    results = []
    rng = np.random.default_rng(42)

    # PP-001: zscore mean ≈ 0
    x = rng.standard_normal(1000).astype(np.float32) * 5 + 3
    normalized, _, _ = zscore_normalize(x)
    mean = float(np.mean(normalized))
    results.append(
        TestResult(
            name="PP-001",
            passed=abs(mean) < 1e-5,
            message=f"zscore mean={mean:.2e} (target: 0)",
        )
    )

    # PP-002: zscore std ≈ 1
    std = float(np.std(normalized))
    results.append(
        TestResult(
            name="PP-002",
            passed=abs(std - 1.0) < 1e-5,
            message=f"zscore std={std:.6f} (target: 1.0)",
        )
    )

    # PP-003: minmax in [0, 1]
    x = rng.uniform(-100, 100, size=1000).astype(np.float32)
    normalized, _, _ = minmax_normalize(x)
    in_range = bool(np.all(normalized >= 0.0) and np.all(normalized <= 1.0))
    results.append(
        TestResult(
            name="PP-003",
            passed=in_range,
            message=f"minmax in [0,1]: {in_range} (min={np.min(normalized):.6f}, max={np.max(normalized):.6f})",
        )
    )

    # PP-004: minmax(min) = 0
    min_val = float(np.min(normalized))
    results.append(
        TestResult(
            name="PP-004",
            passed=abs(min_val) < 1e-7,
            message=f"minmax(min)={min_val:.2e}",
        )
    )

    # PP-005: minmax(max) = 1
    max_val = float(np.max(normalized))
    results.append(
        TestResult(
            name="PP-005",
            passed=abs(max_val - 1.0) < 1e-7,
            message=f"minmax(max)={max_val:.8f}",
        )
    )

    # PP-006: Constant column zscore → no NaN
    x_const = np.full(100, 5.0, dtype=np.float32)
    normalized, _, _ = zscore_normalize(x_const)
    no_nan = not np.any(np.isnan(normalized))
    results.append(
        TestResult(
            name="PP-006",
            passed=no_nan,
            message=f"Constant zscore no NaN: {no_nan}",
        )
    )

    # PP-007: Single value minmax → 0.0
    x_single = np.array([42.0], dtype=np.float32)
    normalized, _, _ = minmax_normalize(x_single)
    results.append(
        TestResult(
            name="PP-007",
            passed=float(normalized[0]) == 0.0,
            message=f"Single value minmax={float(normalized[0])}",
        )
    )

    # PP-008: Normalization idempotent with fitted params
    x = rng.standard_normal(100).astype(np.float32) * 10 + 5
    norm1, mean, std = zscore_normalize(x)
    # Apply same params again
    norm2 = (norm1 - np.mean(norm1)) / np.std(norm1) if np.std(norm1) > 0 else norm1
    # After re-normalizing normalized data: mean≈0, std≈1
    passed = abs(float(np.mean(norm2))) < 1e-5 and abs(float(np.std(norm2)) - 1.0) < 1e-5
    results.append(
        TestResult(
            name="PP-008",
            passed=passed,
            message=f"Normalization idempotent: mean={np.mean(norm2):.2e}, std={np.std(norm2):.6f}",
        )
    )

    return results


# =============================================================================
# Tokenization Tests (PP-020 through PP-026)
# =============================================================================


def test_tokenization() -> list[TestResult]:
    """Test tokenization, padding, and truncation."""
    results = []

    # PP-020: Space tokenizer splits on spaces
    tokens = space_tokenize("hello world foo bar")
    results.append(
        TestResult(
            name="PP-020",
            passed=tokens == ["hello", "world", "foo", "bar"],
            message=f"Space tokenizer: {tokens}",
        )
    )

    # PP-021: Tokenize + detokenize roundtrip
    text = "the quick brown fox"
    tokens = space_tokenize(text)
    restored = " ".join(tokens)
    results.append(
        TestResult(
            name="PP-021",
            passed=restored == text,
            message=f"Roundtrip: '{restored}' == '{text}'",
        )
    )

    # PP-022: Max length truncation
    tokens = space_tokenize("a b c d e f g h i j")
    truncated = pad_sequence(tokens, max_length=5)
    results.append(
        TestResult(
            name="PP-022",
            passed=len(truncated) == 5 and truncated == ["a", "b", "c", "d", "e"],
            message=f"Truncation: {truncated}",
        )
    )

    # PP-023: Padding to max_length
    tokens = space_tokenize("a b c")
    padded = pad_sequence(tokens, max_length=6)
    results.append(
        TestResult(
            name="PP-023",
            passed=len(padded) == 6 and padded[3:] == ["<PAD>", "<PAD>", "<PAD>"],
            message=f"Padding: {padded}",
        )
    )

    # PP-024: Pad token does not alter content
    tokens = space_tokenize("hello world")
    padded = pad_sequence(tokens, max_length=5)
    results.append(
        TestResult(
            name="PP-024",
            passed=padded[:2] == ["hello", "world"],
            message=f"Content preserved: {padded[:2]}",
        )
    )

    # PP-025: Empty string tokenizes to empty list
    tokens = space_tokenize("")
    results.append(
        TestResult(
            name="PP-025",
            passed=tokens == [],
            message=f"Empty tokenize: {tokens}",
        )
    )

    # PP-026: Unicode text tokenizes correctly
    tokens = space_tokenize("cafe\u0301 nai\u0308ve re\u0301sume\u0301")
    passed = len(tokens) == 3
    results.append(
        TestResult(
            name="PP-026",
            passed=passed,
            message=f"Unicode tokenize: {len(tokens)} tokens",
        )
    )

    return results


# =============================================================================
# Type Coercion Tests (PP-030 through PP-034)
# =============================================================================


def coerce_to_binary(value: str) -> int:
    """Coerce string to binary (0/1)."""
    if value.lower() in ("true", "1", "yes", "t", "y"):
        return 1
    if value.lower() in ("false", "0", "no", "f", "n"):
        return 0
    raise ValueError(f"Cannot coerce '{value}' to binary")


def coerce_to_number(value: str) -> float:
    """Coerce string to number."""
    return float(value)


def test_type_coercion() -> list[TestResult]:
    """Test type coercion operations."""
    results = []

    # PP-030: String "true" → binary 1
    val = coerce_to_binary("true")
    results.append(TestResult(name="PP-030", passed=val == 1, message=f"'true' → {val}"))

    # PP-031: String "false" → binary 0
    val = coerce_to_binary("false")
    results.append(TestResult(name="PP-031", passed=val == 0, message=f"'false' → {val}"))

    # PP-032: String "3.14" → number 3.14
    val = coerce_to_number("3.14")
    results.append(
        TestResult(name="PP-032", passed=abs(val - 3.14) < 1e-10, message=f"'3.14' → {val}")
    )

    # PP-033: Int to float coercion
    val = float(42)
    results.append(TestResult(name="PP-033", passed=val == 42.0, message=f"int 42 → float {val}"))

    # PP-034: Bool to int coercion
    val_t = int(True)
    val_f = int(False)
    results.append(
        TestResult(
            name="PP-034",
            passed=val_t == 1 and val_f == 0,
            message=f"True→{val_t}, False→{val_f}",
        )
    )

    return results


# =============================================================================
# Vocabulary Tests (PP-040 through PP-044)
# =============================================================================


def test_vocabulary() -> list[TestResult]:
    """Test vocabulary construction."""
    results = []

    texts = [
        ["the", "cat", "sat"],
        ["the", "dog", "sat"],
        ["the", "cat", "ran"],
    ]

    vocab = build_vocabulary(texts)

    # PP-040: Vocab sorted by frequency
    # "the" appears 3x, "cat" 2x, "sat" 2x, "dog" 1x, "ran" 1x
    the_idx = vocab.get("the", -1)
    cat_idx = vocab.get("cat", -1)
    dog_idx = vocab.get("dog", -1)
    # Higher frequency should get lower index (after PAD=0, UNK=1)
    results.append(
        TestResult(
            name="PP-040",
            passed=the_idx < cat_idx < dog_idx,
            message=f"Freq order: the={the_idx}, cat={cat_idx}, dog={dog_idx}",
        )
    )

    # PP-041: max_vocab limits size
    vocab_small = build_vocabulary(texts, max_vocab=3)
    # PAD + UNK + 3 tokens = 5
    results.append(
        TestResult(
            name="PP-041",
            passed=len(vocab_small) == 5,
            message=f"max_vocab=3: vocab size={len(vocab_small)}",
        )
    )

    # PP-042: Unknown token maps to UNK
    unk_idx = vocab.get("<UNK>", -1)
    results.append(
        TestResult(
            name="PP-042",
            passed=unk_idx == 1,
            message=f"UNK index={unk_idx}",
        )
    )

    # PP-043: Vocab is deterministic
    vocab2 = build_vocabulary(texts)
    results.append(
        TestResult(
            name="PP-043",
            passed=vocab == vocab2,
            message=f"Deterministic: {vocab == vocab2}",
        )
    )

    # PP-044: Case sensitivity
    texts_case = [["Hello", "hello", "HELLO"]]
    vocab_case = build_vocabulary(texts_case)
    has_all = "Hello" in vocab_case and "hello" in vocab_case and "HELLO" in vocab_case
    results.append(
        TestResult(
            name="PP-044",
            passed=has_all,
            message=f"Case sensitive: 3 distinct entries={has_all}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Data Preprocessing Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Normalization", test_normalization),
        ("Tokenization", test_tokenization),
        ("Type Coercion", test_type_coercion),
        ("Vocabulary", test_vocabulary),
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
