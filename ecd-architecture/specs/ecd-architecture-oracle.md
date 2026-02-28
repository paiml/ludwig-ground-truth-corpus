# ECD Architecture Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate Encoder-Combiner-Decoder pipeline shape invariants

---

## 1. Overview

Ludwig's ECD architecture composes three stages:
1. **Encoders**: Map each input feature to an embedding vector
2. **Combiner**: Fuse all encoder outputs into a single representation
3. **Decoders**: Map combined representation to each output feature

This oracle validates shape invariants at each stage boundary.

---

## 2. Combiner Shape Invariants

| Combiner | Input | Output |
|----------|-------|--------|
| concat | [(batch, d_1), ..., (batch, d_n)] | (batch, sum(d_i)) |
| tabnet | [(batch, d_1), ..., (batch, d_n)] | (batch, output_dim) |
| transformer | [(batch, d_1), ..., (batch, d_n)] | (batch, output_dim) |
| sequence | [(batch, d_1), ..., (batch, d_n)] | (batch, hidden) |
| comparator | [(batch, d_1), (batch, d_2)] | (batch, 2*d) |

---

## 3. Decoder Output Invariants

| Target Type | Output Shape | Constraint |
|-------------|-------------|------------|
| binary | (batch, 1) | Values in [0, 1] after sigmoid |
| category | (batch, num_classes) | Probabilities sum to 1.0 |
| number | (batch, 1) | Unbounded real |
| sequence | (batch, seq_len, vocab) | Per-step logits |
