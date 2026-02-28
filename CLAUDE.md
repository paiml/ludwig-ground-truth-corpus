# CLAUDE.md

## Project Overview

Ludwig Ground Truth Corpus — a Popperian falsification test corpus for the
[Ludwig AI](https://github.com/ludwig-ai/ludwig) declarative deep learning framework
(Linux Foundation AI & Data, ex-Uber).

**Methodology:** Attempt to break, not verify (Karl Popper).

## Ludwig Architecture

Ludwig uses an Encoder-Combiner-Decoder (ECD) architecture:
- **Encoders** map raw features to embeddings (one per input feature)
- **Combiners** fuse encoder outputs (concat, tabnet, transformer, comparator, sequence)
- **Decoders** map combined representation to targets (one per output feature)
- **13 feature types**: binary, number, category, bag, set, sequence, text, timeseries,
  image, audio, date, h3, vector

## Code Search Policy

**NEVER use grep or rg for code discovery. ALWAYS use `pmat query`.**

```bash
# Find functions by intent
pmat query "config validation" --limit 10

# Find with fault annotations
pmat query "encoder shape" --faults

# Include source code
pmat query "preprocessing" --include-source --limit 5

# Git history search
pmat query "fix normalization" -G
```

## Build Commands

```bash
# All commands use uv (NEVER pip/conda/venv)
make lint          # ruff check + bashrs make lint
make typecheck     # ty check
make test          # Run all 7 domains via uv run
make test-fast     # Tier 1 domains only

# Per-domain
make test-config-validation
make test-feature-encoding
make test-data-preprocessing
make test-ecd-architecture
make test-training-determinism
make test-serving-fidelity
make test-llm-fine-tuning

# Quality tiers (Certeza methodology)
make tier1         # lint + typecheck (<5s)
make tier2         # tier1 + test-fast (<30s)
make tier3         # tier1 + test (<2min)
make tier4         # tier3 + comply (<5min)

# Compliance
make comply        # pmat comply check + bashrs make lint
```

## 7 Falsification Domains (~280 tests)

| Domain | Tier | Tests | Key Claims |
|--------|------|-------|------------|
| config-validation | 1 | ~50 | Invalid configs rejected; schema roundtrip |
| feature-encoding | 1 | ~45 | Encoder output shapes; dtype consistency |
| data-preprocessing | 1 | ~45 | Normalization; missing values; tokenization |
| ecd-architecture | 2 | ~40 | Combiner shapes; decoder-target match |
| training-determinism | 2 | ~40 | Seed determinism; loss monotonicity |
| serving-fidelity | 2 | ~30 | Predict/eval parity; export fidelity |
| llm-fine-tuning | 3 | ~30 | LoRA rank math; QLoRA properties |

## Test Script Pattern

All scripts use PEP 723 inline metadata for `uv run` without venv:

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.24"]
# ///
```

Scripts do NOT import `ludwig`. They validate mathematical/logical properties
independently. Oracle generators (in `oracle/`) DO import Ludwig.

## Tolerance Standards

| Type | Tolerance |
|------|-----------|
| fp32 | atol=1e-5, rtol=1e-4 |
| fp16 | atol=1e-3 |
| shapes | exact |
| strings | exact (Unicode NFC) |
| probabilities | atol=1e-6, sum=1.0 |
