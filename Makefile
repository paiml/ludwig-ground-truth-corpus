.SUFFIXES:
.DELETE_ON_ERROR:
.ONESHELL:

.PHONY: all lint lint-python lint-makefile typecheck test test-fast comply clean format
.PHONY: test-config-validation test-feature-encoding test-data-preprocessing
.PHONY: test-ecd-architecture test-training-determinism test-serving-fidelity
.PHONY: test-llm-fine-tuning
.PHONY: tier1 tier2 tier3 tier4

# Default
all: tier2

# =============================================================================
# Quality Tiers (Certeza Methodology)
# =============================================================================

# Tier 1: On-save (<5s)
tier1: lint typecheck

# Tier 2: Pre-commit (<30s)
tier2: tier1 test-fast

# Tier 3: Pre-push (<2min)
tier3: tier1 test

# Tier 4: CI/CD (<5min)
tier4: tier3 comply

# =============================================================================
# Linting
# =============================================================================

lint: lint-python lint-makefile

lint-python:
	uv run ruff check .
	uv run ruff format --check .

lint-makefile:
	bashrs make lint Makefile

format:
	uv run ruff format .
	uv run ruff check --fix .

# =============================================================================
# Type Checking
# =============================================================================

typecheck:
	uv run --with ty ty check .

# =============================================================================
# Testing
# =============================================================================

test:
	uv run run_all_tests.py

test-fast: test-config-validation test-feature-encoding test-data-preprocessing

# Per-domain targets
test-config-validation:
	uv run config-validation/scripts/test_config_validation.py

test-feature-encoding:
	uv run feature-encoding/scripts/test_encoder_shapes.py

test-data-preprocessing:
	uv run data-preprocessing/scripts/test_preprocessing.py
	uv run data-preprocessing/scripts/test_missing_values.py

test-ecd-architecture:
	uv run ecd-architecture/scripts/test_combiner_parity.py
	uv run ecd-architecture/scripts/test_ecd_pipeline.py

test-training-determinism:
	uv run training-determinism/scripts/test_training_determinism.py

test-serving-fidelity:
	uv run serving-fidelity/scripts/test_serving_fidelity.py
	uv run serving-fidelity/scripts/test_export_parity.py

test-llm-fine-tuning:
	uv run llm-fine-tuning/scripts/test_lora_properties.py
	uv run llm-fine-tuning/scripts/test_quantization_properties.py

# =============================================================================
# Compliance
# =============================================================================

comply:
	python3 scripts/check_quality_gate.py
	bashrs make lint Makefile

# =============================================================================
# Clean
# =============================================================================

clean:
	-rm -rf __pycache__ .ruff_cache htmlcov .coverage
	-find . -type d -name "__pycache__" -print0 2>/dev/null | xargs -0 rm -rf || exit 1
	-find . -type f -name "*.pyc" -delete 2>/dev/null
