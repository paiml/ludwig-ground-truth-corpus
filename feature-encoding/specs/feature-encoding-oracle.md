# Feature Encoding Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate encoder output shapes and properties for all 13 Ludwig feature types

---

## 1. Overview

Each Ludwig feature type has associated encoders that transform raw input into
fixed-dimensional embeddings. This oracle validates:
- Output tensor shapes match specification
- Dtype consistency (fp32 in, fp32 out)
- Batch dimension preservation
- Determinism with fixed seed

---

## 2. Shape Specifications

| Feature Type | Encoder | Expected Output Shape |
|-------------|---------|----------------------|
| binary | passthrough | (batch, 1) |
| number | passthrough | (batch, 1) |
| number | dense(out=d) | (batch, d) |
| category | dense(embed=d) | (batch, d) |
| text | stacked_cnn(filters=f) | (batch, f) |
| text | rnn(hidden=h) | (batch, h) |
| image | stacked_cnn | (batch, c*h*w) |
| sequence | rnn(hidden=h) | (batch, h) |
| vector | passthrough | (batch, input_dim) |
| vector | dense(out=d) | (batch, d) |

---

## 3. Invariants

1. **Batch preservation**: dim(0) always equals batch size
2. **Dtype preservation**: fp32 input → fp32 output (unless mixed precision)
3. **Determinism**: same seed + eval mode → same output
4. **Non-degenerate**: output is not all zeros for non-zero input
