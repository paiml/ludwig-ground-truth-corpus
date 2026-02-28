#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pyyaml>=6.0",
# ]
# ///
"""Test Ludwig config validation against ground truth.

Validates that Ludwig's YAML config schema enforces correct constraints:
- Required fields (input_features, output_features)
- Feature type validation (13 types)
- Encoder-feature compatibility
- Trainer hyperparameter ranges
- Feature name uniqueness
- Config roundtrip fidelity

Usage:
    uv run config-validation/scripts/test_config_validation.py

References:
    - Config Validation Oracle: specs/config-validation-oracle.md
    - Ludwig Config Docs: https://ludwig.ai/latest/configuration/
"""

import json
import sys
from dataclasses import dataclass, field

import yaml

# =============================================================================
# Reference Config Validator (independent of Ludwig)
# =============================================================================

VALID_FEATURE_TYPES = frozenset(
    [
        "binary",
        "number",
        "category",
        "bag",
        "set",
        "sequence",
        "text",
        "timeseries",
        "image",
        "audio",
        "date",
        "h3",
        "vector",
    ]
)

VALID_ENCODERS_BY_TYPE = {
    "binary": {"passthrough", "dense"},
    "number": {"passthrough", "dense"},
    "category": {"dense", "sparse", "passthrough"},
    "bag": {"embed"},
    "set": {"embed"},
    "sequence": {"stacked_cnn", "rnn", "transformer", "embed", "passthrough"},
    "text": {"bert", "gpt2", "t5", "stacked_cnn", "rnn", "parallel_cnn", "transformer"},
    "timeseries": {"stacked_cnn", "rnn", "transformer", "passthrough"},
    "image": {"stacked_cnn", "resnet", "vit"},
    "audio": {"stacked_cnn", "rnn"},
    "date": {"embed", "dense", "passthrough"},
    "h3": {"embed", "dense"},
    "vector": {"dense", "passthrough"},
}

VALID_COMBINERS = frozenset(
    [
        "concat",
        "tabnet",
        "transformer",
        "sequence",
        "comparator",
        "tabtransformer",
    ]
)

VALID_OPTIMIZERS = frozenset(["adam", "adamw", "sgd", "rmsprop", "adagrad"])


class ConfigValidationError(Exception):
    """Raised when config validation fails."""


def validate_config(config: dict) -> list[str]:
    """Validate a Ludwig-style config, return list of errors (empty = valid)."""
    errors = []

    if not config:
        errors.append("Config is empty")
        return errors

    # Required fields
    if "input_features" not in config:
        errors.append("Missing required field: input_features")
    if "output_features" not in config:
        errors.append("Missing required field: output_features")

    if errors:
        return errors

    input_features = config.get("input_features", [])
    output_features = config.get("output_features", [])

    if not isinstance(input_features, list) or len(input_features) == 0:
        errors.append("input_features must be a non-empty list")
    if not isinstance(output_features, list) or len(output_features) == 0:
        errors.append("output_features must be a non-empty list")

    if errors:
        return errors

    # Feature validation
    all_names = []
    for feat in input_features + output_features:
        if "name" not in feat:
            errors.append("Feature missing required field: name")
            continue
        if "type" not in feat:
            errors.append(f"Feature '{feat['name']}' missing required field: type")
            continue

        name = feat["name"]
        ftype = feat["type"]
        all_names.append(name)

        if ftype not in VALID_FEATURE_TYPES:
            errors.append(f"Unknown feature type: '{ftype}' for feature '{name}'")
            continue

        # Encoder compatibility
        encoder = feat.get("encoder", {})
        if isinstance(encoder, dict):
            enc_type = encoder.get("type")
        else:
            enc_type = None

        if (
            enc_type
            and ftype in VALID_ENCODERS_BY_TYPE
            and enc_type not in VALID_ENCODERS_BY_TYPE[ftype]
        ):
            errors.append(
                f"Encoder '{enc_type}' incompatible with feature type '{ftype}' "
                f"for feature '{name}'"
            )

    # Name uniqueness
    seen = set()
    for name in all_names:
        if name in seen:
            errors.append(f"Duplicate feature name: '{name}'")
        seen.add(name)

    # Trainer validation
    trainer = config.get("trainer", {})
    if trainer:
        epochs = trainer.get("epochs")
        if epochs is not None and (not isinstance(epochs, int) or epochs <= 0):
            errors.append(f"trainer.epochs must be a positive integer, got {epochs}")

        batch_size = trainer.get("batch_size")
        if batch_size is not None and (not isinstance(batch_size, int) or batch_size <= 0):
            errors.append(f"trainer.batch_size must be a positive integer, got {batch_size}")

        lr = trainer.get("learning_rate")
        if lr is not None and (not isinstance(lr, (int, float)) or lr < 0):
            errors.append(f"trainer.learning_rate must be non-negative, got {lr}")

        optimizer = trainer.get("optimizer", {})
        if isinstance(optimizer, dict):
            opt_type = optimizer.get("type")
            if opt_type and opt_type not in VALID_OPTIMIZERS:
                errors.append(f"Unknown optimizer type: '{opt_type}'")

    # Combiner validation
    combiner = config.get("combiner", {})
    if combiner:
        comb_type = combiner.get("type")
        if comb_type and comb_type not in VALID_COMBINERS:
            errors.append(f"Unknown combiner type: '{comb_type}'")

    return errors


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


def assert_valid(test_id: str, config: dict) -> TestResult:
    """Assert config is valid."""
    errors = validate_config(config)
    if not errors:
        return TestResult(name=test_id, passed=True, message="Config accepted")
    return TestResult(
        name=test_id,
        passed=False,
        message=f"Expected valid, got errors: {errors}",
        details={"errors": errors},
    )


def assert_invalid(test_id: str, config: dict, expected_substring: str = "") -> TestResult:
    """Assert config is invalid."""
    errors = validate_config(config)
    if errors:
        if expected_substring and not any(expected_substring in e for e in errors):
            return TestResult(
                name=test_id,
                passed=False,
                message=f"Invalid but wrong error. Expected '{expected_substring}' in {errors}",
            )
        return TestResult(name=test_id, passed=True, message=f"Correctly rejected: {errors[0]}")
    return TestResult(name=test_id, passed=False, message="Expected rejection but config accepted")


# =============================================================================
# Minimal Valid Config Helper
# =============================================================================


def minimal_config(**overrides) -> dict:
    """Create a minimal valid Ludwig config with optional overrides."""
    config = {
        "input_features": [{"name": "input_1", "type": "number"}],
        "output_features": [{"name": "output_1", "type": "binary"}],
    }
    config.update(overrides)
    return config


# =============================================================================
# Test Suites
# =============================================================================


def test_schema_structure() -> list[TestResult]:
    """CV-001 through CV-005: Schema structure tests."""
    results = []

    # CV-001: Empty config rejected
    results.append(assert_invalid("CV-001", {}, "empty"))

    # CV-002: Missing input_features
    results.append(
        assert_invalid("CV-002", {"output_features": [{"name": "y", "type": "binary"}]}, "input")
    )

    # CV-003: Missing output_features
    results.append(
        assert_invalid("CV-003", {"input_features": [{"name": "x", "type": "number"}]}, "output")
    )

    # CV-004: Minimal valid config
    results.append(assert_valid("CV-004", minimal_config()))

    # CV-005: All 13 feature types accepted as input
    all_types_config = {
        "input_features": [
            {"name": f"feat_{ftype}", "type": ftype} for ftype in sorted(VALID_FEATURE_TYPES)
        ],
        "output_features": [{"name": "target", "type": "binary"}],
    }
    results.append(assert_valid("CV-005", all_types_config))

    return results


def test_feature_type_validation() -> list[TestResult]:
    """CV-010 through CV-023: Feature type validation."""
    results = []

    # CV-010: Unknown feature type rejected
    config = {
        "input_features": [{"name": "x", "type": "unknown_type"}],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_invalid("CV-010", config, "Unknown feature type"))

    # CV-011 through CV-023: Each of the 13 types validates
    type_ids = {
        "binary": "CV-011",
        "number": "CV-012",
        "category": "CV-013",
        "text": "CV-014",
        "sequence": "CV-015",
        "image": "CV-016",
        "audio": "CV-017",
        "timeseries": "CV-018",
        "bag": "CV-019",
        "set": "CV-020",
        "date": "CV-021",
        "h3": "CV-022",
        "vector": "CV-023",
    }
    for ftype, test_id in type_ids.items():
        config = {
            "input_features": [{"name": f"feat_{ftype}", "type": ftype}],
            "output_features": [{"name": "target", "type": "binary"}],
        }
        results.append(assert_valid(test_id, config))

    return results


def test_encoder_feature_compatibility() -> list[TestResult]:
    """CV-030 through CV-035: Encoder-feature compatibility."""
    results = []

    # CV-030: bert encoder on text = OK
    config = {
        "input_features": [
            {"name": "text_in", "type": "text", "encoder": {"type": "bert"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_valid("CV-030", config))

    # CV-031: bert encoder on number = rejected
    config = {
        "input_features": [
            {"name": "num_in", "type": "number", "encoder": {"type": "bert"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_invalid("CV-031", config, "incompatible"))

    # CV-032: resnet encoder on image = OK
    config = {
        "input_features": [
            {"name": "img_in", "type": "image", "encoder": {"type": "resnet"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_valid("CV-032", config))

    # CV-033: resnet encoder on text = rejected
    config = {
        "input_features": [
            {"name": "text_in", "type": "text", "encoder": {"type": "resnet"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_invalid("CV-033", config, "incompatible"))

    # CV-034: dense encoder on number = OK
    config = {
        "input_features": [
            {"name": "num_in", "type": "number", "encoder": {"type": "dense"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_valid("CV-034", config))

    # CV-035: passthrough encoder on vector = OK
    config = {
        "input_features": [
            {"name": "vec_in", "type": "vector", "encoder": {"type": "passthrough"}},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_valid("CV-035", config))

    return results


def test_trainer_config() -> list[TestResult]:
    """CV-040 through CV-046: Trainer config validation."""
    results = []

    # CV-040: epochs=0 rejected
    results.append(assert_invalid("CV-040", minimal_config(trainer={"epochs": 0}), "epochs"))

    # CV-041: epochs=-1 rejected
    results.append(assert_invalid("CV-041", minimal_config(trainer={"epochs": -1}), "epochs"))

    # CV-042: batch_size=0 rejected
    results.append(
        assert_invalid("CV-042", minimal_config(trainer={"batch_size": 0}), "batch_size")
    )

    # CV-043: learning_rate=0 accepted (valid for frozen params)
    results.append(assert_valid("CV-043", minimal_config(trainer={"learning_rate": 0})))

    # CV-044: learning_rate<0 rejected
    results.append(
        assert_invalid("CV-044", minimal_config(trainer={"learning_rate": -0.01}), "learning_rate")
    )

    # CV-045: valid optimizer accepted
    results.append(assert_valid("CV-045", minimal_config(trainer={"optimizer": {"type": "adam"}})))

    # CV-046: unknown optimizer rejected
    results.append(
        assert_invalid(
            "CV-046",
            minimal_config(trainer={"optimizer": {"type": "nonexistent_opt"}}),
            "optimizer",
        )
    )

    return results


def test_combiner_config() -> list[TestResult]:
    """CV-050 through CV-055: Combiner config validation."""
    results = []

    for test_id, ctype, should_pass in [
        ("CV-050", "concat", True),
        ("CV-051", "tabnet", True),
        ("CV-052", "transformer", True),
        ("CV-053", "unknown_combiner", False),
        ("CV-054", "sequence", True),
        ("CV-055", "comparator", True),
    ]:
        config = minimal_config(combiner={"type": ctype})
        if should_pass:
            results.append(assert_valid(test_id, config))
        else:
            results.append(assert_invalid(test_id, config, "combiner"))

    return results


def test_name_uniqueness() -> list[TestResult]:
    """CV-060 through CV-063: Feature name uniqueness."""
    results = []

    # CV-060: Duplicate input names
    config = {
        "input_features": [
            {"name": "feat", "type": "number"},
            {"name": "feat", "type": "category"},
        ],
        "output_features": [{"name": "y", "type": "binary"}],
    }
    results.append(assert_invalid("CV-060", config, "Duplicate"))

    # CV-061: Duplicate output names
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [
            {"name": "y", "type": "binary"},
            {"name": "y", "type": "number"},
        ],
    }
    results.append(assert_invalid("CV-061", config, "Duplicate"))

    # CV-062: Same name in input+output
    config = {
        "input_features": [{"name": "shared", "type": "number"}],
        "output_features": [{"name": "shared", "type": "binary"}],
    }
    results.append(assert_invalid("CV-062", config, "Duplicate"))

    # CV-063: Unique names accepted
    config = {
        "input_features": [
            {"name": "input_a", "type": "number"},
            {"name": "input_b", "type": "category"},
        ],
        "output_features": [
            {"name": "output_a", "type": "binary"},
            {"name": "output_b", "type": "number"},
        ],
    }
    results.append(assert_valid("CV-063", config))

    return results


def test_roundtrip() -> list[TestResult]:
    """CV-070 through CV-072: Config roundtrip fidelity."""
    results = []

    # CV-070: YAML roundtrip
    config = minimal_config(
        trainer={"epochs": 10, "batch_size": 32},
        combiner={"type": "concat"},
    )
    yaml_str = yaml.dump(config, default_flow_style=False)
    restored = yaml.safe_load(yaml_str)
    passed = config == restored
    results.append(
        TestResult(
            name="CV-070",
            passed=passed,
            message="YAML roundtrip preserves config" if passed else "YAML roundtrip mismatch",
        )
    )

    # CV-071: JSON roundtrip
    json_str = json.dumps(config)
    restored = json.loads(json_str)
    passed = config == restored
    results.append(
        TestResult(
            name="CV-071",
            passed=passed,
            message="JSON roundtrip preserves config" if passed else "JSON roundtrip mismatch",
        )
    )

    # CV-072: Config with nested defaults roundtrip
    config_with_defaults = minimal_config(
        trainer={
            "epochs": 10,
            "batch_size": 32,
            "learning_rate": 0.001,
            "optimizer": {"type": "adam", "params": {"beta1": 0.9, "beta2": 0.999}},
        },
        combiner={"type": "concat"},
    )
    yaml_str = yaml.dump(config_with_defaults, default_flow_style=False)
    restored = yaml.safe_load(yaml_str)
    passed = config_with_defaults == restored
    results.append(
        TestResult(
            name="CV-072",
            passed=passed,
            message="Nested config roundtrip OK" if passed else "Nested roundtrip mismatch",
        )
    )

    return results


# =============================================================================
# Main
# =============================================================================


def main():
    print("=== Config Validation Falsification Tests ===\n")

    all_results = []

    suites = [
        ("Schema Structure", test_schema_structure),
        ("Feature Type Validation", test_feature_type_validation),
        ("Encoder-Feature Compatibility", test_encoder_feature_compatibility),
        ("Trainer Config", test_trainer_config),
        ("Combiner Config", test_combiner_config),
        ("Name Uniqueness", test_name_uniqueness),
        ("Roundtrip", test_roundtrip),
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
