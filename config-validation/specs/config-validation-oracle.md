# Config Validation Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate Ludwig YAML config schema enforcement

---

## 1. Overview

Ludwig uses a declarative YAML config to define models. The config validator must:
- Reject invalid configs with clear errors
- Accept all valid configs
- Enforce feature type / encoder compatibility
- Validate trainer hyperparameter ranges
- Ensure feature name uniqueness

---

## 2. Test Categories

### 2.1 Schema Structure

| ID | Test | Expected | Tolerance |
|----|------|----------|-----------|
| CV-001 | Empty config rejected | ValidationError | Exact |
| CV-002 | Missing input_features | ValidationError | Exact |
| CV-003 | Missing output_features | ValidationError | Exact |
| CV-004 | Minimal valid config | OK | Exact |
| CV-005 | All 13 feature types | OK | Exact |

### 2.2 Feature Type Validation

All 13 Ludwig feature types must be accepted: binary, number, category, bag,
set, sequence, text, timeseries, image, audio, date, h3, vector.
Unknown types must be rejected.

### 2.3 Encoder-Feature Compatibility

Encoders are type-specific. Cross-type assignment must be rejected:
- Text encoders (bert, rnn, cnn) only on text/sequence
- Image encoders (resnet, vit) only on image
- Numeric encoders (dense, passthrough) on number/vector/binary

### 2.4 Trainer Parameters

- epochs > 0
- batch_size > 0
- learning_rate >= 0
- Valid optimizer types: adam, adamw, sgd, rmsprop

### 2.5 Name Uniqueness

Feature names must be unique across all inputs and outputs.

### 2.6 Roundtrip

Config serialized to YAML/JSON and deserialized must produce identical config.

---

## 3. Reference Implementation

The test script implements a config validator using Pydantic-style dataclasses,
independent of Ludwig. This validates that the schema rules are
mathematically/logically sound, not that Ludwig implements them correctly.
