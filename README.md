# Ludwig Ground Truth Corpus

![Popperian Falsification](https://img.shields.io/badge/Popperian-Falsification-red?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-~280-blue?style=for-the-badge)
![Domains](https://img.shields.io/badge/Domains-7-blue?style=for-the-badge)

**Cross-implementation validation corpus for Ludwig declarative deep learning**

*"The wrong view of science betrays itself in the craving to be right"* — Karl Popper

---

| | |
|---|---|
| **Methodology** | Popperian Falsification |
| **Analysis Date** | 2026-02-28 |
| **Framework** | Ludwig (Linux Foundation AI & Data) |
| **Test Coverage** | ~280 falsification tests across 7 domains |

---

## Overview

Falsification test corpus for [Ludwig AI](https://github.com/ludwig-ai/ludwig),
the declarative deep learning framework. Tests validate mathematical and logical
properties of Ludwig's Encoder-Combiner-Decoder (ECD) architecture, YAML config
validation, 13 feature types, and LLM fine-tuning support.

Scripts do NOT import `ludwig` — they validate properties independently using
reference implementations. Oracle generators DO import Ludwig to capture golden
outputs.

---

## Repository Structure

```
ludwig-ground-truth-corpus/
├── CLAUDE.md                        # Agent instructions
├── README.md                        # This file
├── CATALOG.md                       # Ludwig module analysis
├── QA-CHECKLIST.md                  # Master 280-test checklist
├── Makefile                         # Quality gates (uv + bashrs)
├── pyproject.toml                   # ruff, ty, coverage
├── run_all_tests.py                 # Cross-domain aggregator
│
├── config-validation/               # Domain 1 (Tier 1)
│   ├── specs/
│   ├── scripts/test_config_validation.py
│   └── oracle/
│
├── feature-encoding/                # Domain 2 (Tier 1)
│   ├── specs/
│   ├── scripts/test_encoder_shapes.py
│   └── oracle/
│
├── data-preprocessing/              # Domain 3 (Tier 1)
│   ├── specs/
│   ├── scripts/
│   └── oracle/
│
├── ecd-architecture/                # Domain 4 (Tier 2)
│   ├── specs/
│   ├── scripts/
│   └── oracle/
│
├── training-determinism/            # Domain 5 (Tier 2)
│   ├── specs/
│   ├── scripts/
│   └── oracle/
│
├── serving-fidelity/                # Domain 6 (Tier 2)
│   ├── specs/
│   ├── scripts/
│   └── oracle/
│
└── llm-fine-tuning/                 # Domain 7 (Tier 3)
    ├── specs/
    ├── scripts/
    └── oracle/
```

---

## Priority Tiers

### Tier 1: Core Correctness

| Domain | Tests | Purpose |
|--------|-------|---------|
| config-validation | ~50 | Invalid configs rejected; valid accepted; schema roundtrip |
| feature-encoding | ~45 | Encoder output shapes for 13 types; dtype consistency |
| data-preprocessing | ~45 | zscore/minmax; missing values; tokenization; idempotency |

### Tier 2: Pipeline Integrity

| Domain | Tests | Purpose |
|--------|-------|---------|
| ecd-architecture | ~40 | Combiner output shapes; decoder-target match |
| training-determinism | ~40 | Same seed = same weights; loss decreases; checkpoint parity |
| serving-fidelity | ~30 | predict() == eval(); export parity; batch consistency |

### Tier 3: Advanced Features

| Domain | Tests | Purpose |
|--------|-------|---------|
| llm-fine-tuning | ~30 | LoRA rank reduces params; adapter shapes; QLoRA properties |

---

## Quick Start

```bash
# Run all tests
uv run run_all_tests.py

# Run single domain
uv run config-validation/scripts/test_config_validation.py

# Quality gates
make lint        # ruff + bashrs make lint
make typecheck   # ty check
make test        # all domains
make comply      # pmat comply + bashrs
```

---

## Tolerance Standards

| Data Type | Tolerance | Standard |
|-----------|-----------|----------|
| fp32 | atol=1e-5, rtol=1e-4 | IEEE 754 |
| fp16 | atol=1e-3, rtol=1e-2 | IEEE 754 |
| int64 | Exact | None |
| string | Exact | Unicode NFC |
| shapes | Exact | None |
| probabilities | atol=1e-6, sum=1.0 | Simplex |
| timestamp | 1ms | ISO 8601 |

---

## Falsification Principles

1. **Severe Testing**: Tests have high probability of failing if implementation is wrong
2. **Corroboration, Not Verification**: Passing tests provide corroboration, not proof
3. **Self-Contained**: Reference implementations independent of Ludwig
4. **Tolerance Documentation**: IEEE 754 tolerances for floating-point, exact for integers/strings
5. **Pre-Registered**: All 280 test IDs pre-registered in QA-CHECKLIST.md

---

## References

- Popper, K. (1959). The Logic of Scientific Discovery
- Molino, P. et al. (2019). Ludwig: a type-based declarative deep learning toolbox
- Goldberg, D. (1991). What Every Computer Scientist Should Know About FP
- IEEE 754-2019: Floating-Point Arithmetic

---

## License

Apache 2.0
