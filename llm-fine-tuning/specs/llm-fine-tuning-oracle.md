# LLM Fine-Tuning Oracle

**Version:** 1.0.0
**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Purpose:** Validate LoRA/QLoRA mathematical properties for Ludwig LLM fine-tuning

---

## 1. Overview

Ludwig supports LLM fine-tuning via LoRA (Low-Rank Adaptation) and QLoRA
(Quantized LoRA). This oracle validates the mathematical properties of
these methods independent of any framework.

---

## 2. LoRA Mathematics

Given a pretrained weight matrix W in R^(d_out x d_in):

- Decompose update: delta_W = B * A
- B in R^(d_out x r), A in R^(r x d_in), r << min(d_in, d_out)
- Trainable params per layer: r * (d_in + d_out)
- B initialized to zero, A initialized randomly
- Scaling factor: alpha / r
- Merged weight: W' = W + (alpha/r) * B * A

---

## 3. QLoRA Properties

- Base weights quantized to NF4 (4-bit normal float)
- Adapter weights remain in fp32
- Forward: dequant(W_q) + (alpha/r) * B * A
- Double quantization: quantize the quantization constants
- Memory saving: 4-bit base + fp32 adapters << fp32 full

---

## 4. Invariants

1. LoRA B initialized to zero → initial delta_W = 0
2. LoRA trainable params = r * (d_in + d_out) per adapted layer
3. Merged LoRA parity: W + (alpha/r) * B * A (atol=1e-5)
4. Total trainable < 5% of base for reasonable r
5. QLoRA adapter weights are fp32 regardless of base quantization
6. Only specified target modules get adapters
