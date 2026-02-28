"""Shared test harness for Ludwig Ground Truth Corpus.

Provides common test infrastructure used across all 7 falsification domains.
Each test script imports from this module to avoid duplicating the harness.

Usage from test scripts:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from test_harness import TestResult, run_suites
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class TestResult:
    """Result of a single test case."""

    name: str
    passed: bool
    message: str
    details: dict = field(default_factory=dict)


Suite = tuple[str, Callable[[], list[TestResult]]]


def run_suites(title: str, suites: list[Suite]) -> None:
    """Run test suites and print aggregated results.

    Args:
        title: Header for the test run.
        suites: List of (suite_name, suite_fn) pairs.

    Exits with code 1 if any test fails.
    """
    print(f"=== {title} ===\n")

    all_results: list[TestResult] = []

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
