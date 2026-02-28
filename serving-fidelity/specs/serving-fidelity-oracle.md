# Serving Fidelity Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate serving consistency (predict/eval parity, export fidelity)

---

## 1. Overview

Ludwig serving must maintain numerical consistency across:
- predict() vs evaluate() outputs
- Single vs batch prediction
- Native model vs exported model (TorchScript, ONNX)

---

## 2. Parity Invariants

1. predict(x) == evaluate(x).predictions (exact)
2. predict(batch)[i] == predict(batch[i]) (atol=1e-5)
3. TorchScript(x) == predict(x) (atol=1e-5)
4. ONNX(x) == predict(x) (atol=1e-4)

---

## 3. Output Format Invariants

1. Category probabilities sum to 1.0 (atol=1e-6)
2. Binary predictions in [0, 1]
3. Category predictions are valid vocabulary members
4. Number predictions are finite (no NaN/Inf)
