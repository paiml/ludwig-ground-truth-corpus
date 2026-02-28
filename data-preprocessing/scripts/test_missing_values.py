#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.24",
# ]
# ///
"""Test missing value imputation strategies for Ludwig preprocessing.

Validates fill-with-mean, fill-with-median, fill-with-mode, and
fill-with-constant strategies using reference implementations.

Usage:
    uv run data-preprocessing/scripts/test_missing_values.py

References:
    - Preprocessing Oracle: specs/preprocessing-oracle.md
"""

import sys
from collections import Counter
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
# Reference Missing Value Implementations
# =============================================================================


def fill_with_mean(x: np.ndarray) -> np.ndarray:
    """Fill NaN values with column mean."""
    result = x.copy()
    mean = float(np.nanmean(x))
    result[np.isnan(result)] = mean
    return result


def fill_with_median(x: np.ndarray) -> np.ndarray:
    """Fill NaN values with column median."""
    result = x.copy()
    median = float(np.nanmedian(x))
    result[np.isnan(result)] = median
    return result


def fill_with_mode(values: list) -> list:
    """Fill None values with most frequent value."""
    non_missing = [v for v in values if v is not None]
    if not non_missing:
        return values
    counter = Counter(non_missing)
    mode = counter.most_common(1)[0][0]
    return [mode if v is None else v for v in values]


def fill_with_constant(x: np.ndarray, constant: float) -> np.ndarray:
    """Fill NaN values with a constant."""
    result = x.copy()
    result[np.isnan(result)] = constant
    return result


# =============================================================================
# Tests (PP-010 through PP-016)
# =============================================================================


def test_missing_values() -> list[TestResult]:
    """Test missing value imputation strategies."""
    results = []

    # PP-010: Fill with mean
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0], dtype=np.float64)
    filled = fill_with_mean(x)
    expected_mean = (1.0 + 2.0 + 4.0 + 5.0) / 4.0  # = 3.0
    passed = abs(float(filled[2]) - expected_mean) < 1e-10
    results.append(
        TestResult(
            name="PP-010",
            passed=passed,
            message=f"Fill mean: x[2]={filled[2]}, expected={expected_mean}",
        )
    )

    # PP-011: Fill with median
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0], dtype=np.float64)
    filled = fill_with_median(x)
    expected_median = 3.0  # median of [1, 2, 4, 5] = (2+4)/2 = 3.0
    passed = abs(float(filled[2]) - expected_median) < 1e-10
    results.append(
        TestResult(
            name="PP-011",
            passed=passed,
            message=f"Fill median: x[2]={filled[2]}, expected={expected_median}",
        )
    )

    # PP-012: Fill with mode
    values = ["cat", "dog", "cat", None, "bird", "cat"]
    filled = fill_with_mode(values)
    passed = filled[3] == "cat"
    results.append(
        TestResult(
            name="PP-012",
            passed=passed,
            message=f"Fill mode: x[3]='{filled[3]}', expected='cat'",
        )
    )

    # PP-013: Fill with constant
    x = np.array([1.0, np.nan, 3.0, np.nan], dtype=np.float64)
    filled = fill_with_constant(x, constant=-999.0)
    passed = float(filled[1]) == -999.0 and float(filled[3]) == -999.0
    results.append(
        TestResult(
            name="PP-013",
            passed=passed,
            message=f"Fill constant: x[1]={filled[1]}, x[3]={filled[3]}",
        )
    )

    # PP-014: No missing values → unchanged
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    filled = fill_with_mean(x)
    passed = np.array_equal(x, filled)
    results.append(
        TestResult(
            name="PP-014",
            passed=passed,
            message=f"No missing unchanged: {passed}",
        )
    )

    # PP-015: All missing → filled (no NaN remains)
    x = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    filled = fill_with_constant(x, constant=0.0)
    no_nan = not np.any(np.isnan(filled))
    results.append(
        TestResult(
            name="PP-015",
            passed=no_nan,
            message=f"All missing filled: no NaN={no_nan}",
        )
    )

    # PP-016: Fill preserves non-missing
    x = np.array([10.0, np.nan, 30.0, np.nan, 50.0], dtype=np.float64)
    filled = fill_with_mean(x)
    preserved = float(filled[0]) == 10.0 and float(filled[2]) == 30.0 and float(filled[4]) == 50.0
    results.append(
        TestResult(
            name="PP-016",
            passed=preserved,
            message=f"Non-missing preserved: {preserved}",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Missing Value Imputation Falsification Tests ===\n")

    print("Missing Value Tests:")
    results = test_missing_values()
    for r in results:
        icon = "PASS" if r.passed else "FAIL"
        print(f"  [{icon}] {r.name}: {r.message}")

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"\n=== Summary: {passed}/{total} tests passed ===")

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
