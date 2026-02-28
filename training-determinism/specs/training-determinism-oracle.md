# Training Determinism Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate training loop determinism and loss/gradient properties

---

## 1. Overview

Training determinism requires that identical seeds, data, and configs produce
identical model states. This oracle validates:
- Seed-based reproducibility
- Loss monotonicity (early steps)
- Learning rate effects
- Gradient properties
- Checkpoint fidelity

---

## 2. Determinism Invariants

1. Same seed + same data + same config → same final weights (atol=1e-5)
2. Different seed → different weights
3. Loss decreases monotonically for first N steps (given reasonable LR)
4. LR=0 → zero weight change
5. Checkpoint save/load produces identical model state

---

## 3. Gradient Properties

1. All gradients finite (no NaN/Inf)
2. Zero loss → zero gradients
3. Frozen parameters → zero gradients
4. Gradient norm bounded for reasonable inputs
