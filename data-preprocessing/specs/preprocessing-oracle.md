# Data Preprocessing Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate Ludwig preprocessing operations

---

## 1. Overview

Ludwig preprocessing transforms raw data into model-ready tensors:
- Normalization (zscore, minmax)
- Missing value imputation
- Tokenization and padding
- Type coercion
- Vocabulary construction

---

## 2. Normalization Invariants

### zscore: x' = (x - mean) / std
- mean(x') ≈ 0 (atol=1e-5 for full batch)
- std(x') ≈ 1 (atol=1e-5 for full batch)
- Constant column: std=0 → output=0 (not NaN)

### minmax: x' = (x - min) / (max - min)
- min(x') = 0.0
- max(x') = 1.0
- All values in [0, 1]
- Single value: output = 0.0

---

## 3. Missing Value Invariants

- Fill with mean: missing values replaced by column mean
- Fill with median: missing values replaced by column median
- Fill with mode: missing values replaced by most frequent value
- Fill with constant: missing values replaced by specified constant
- Non-missing values unchanged after fill
- No NaN remaining after fill

---

## 4. Tokenization Invariants

- Space tokenizer: split on whitespace boundaries
- Truncation: output length <= max_length
- Padding: output length == max_length (right-padded)
- Pad tokens do not alter content positions
- Roundtrip: tokenize(text) → detokenize → original text
