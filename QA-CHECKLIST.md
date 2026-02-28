# Ludwig Ground Truth Corpus — Master QA Checklist

**Date:** 2026-02-28
**Methodology:** Popperian Falsification
**Total Tests:** ~280 across 7 domains
**Philosophy:** "The wrong view of science betrays itself in the craving to be right" — Karl Popper

---

## Executive Summary

| Domain | Tests | Priority |
|--------|-------|----------|
| Config Validation | ~50 | Tier 1 |
| Feature Encoding | ~45 | Tier 1 |
| Data Preprocessing | ~45 | Tier 1 |
| ECD Architecture | ~40 | Tier 2 |
| Training Determinism | ~40 | Tier 2 |
| Serving Fidelity | ~30 | Tier 2 |
| LLM Fine-Tuning | ~30 | Tier 3 |
| **TOTAL** | **~280** | |

---

## Domain 1: Config Validation (Tier 1)

### Schema Structure
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-001 | Empty config rejected | ValidationError | |
| CV-002 | Missing input_features rejected | ValidationError | |
| CV-003 | Missing output_features rejected | ValidationError | |
| CV-004 | Minimal valid config accepted | OK | |
| CV-005 | All 13 feature types accepted | OK | |

### Feature Type Validation
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-010 | Unknown feature type rejected | ValidationError | |
| CV-011 | binary type validates | OK | |
| CV-012 | number type validates | OK | |
| CV-013 | category type validates | OK | |
| CV-014 | text type validates | OK | |
| CV-015 | sequence type validates | OK | |
| CV-016 | image type validates | OK | |
| CV-017 | audio type validates | OK | |
| CV-018 | timeseries type validates | OK | |
| CV-019 | bag type validates | OK | |
| CV-020 | set type validates | OK | |
| CV-021 | date type validates | OK | |
| CV-022 | h3 type validates | OK | |
| CV-023 | vector type validates | OK | |

### Encoder-Feature Compatibility
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-030 | bert encoder on text | OK | |
| CV-031 | bert encoder on number | Rejected | |
| CV-032 | resnet encoder on image | OK | |
| CV-033 | resnet encoder on text | Rejected | |
| CV-034 | dense encoder on number | OK | |
| CV-035 | passthrough encoder on vector | OK | |

### Trainer Config
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-040 | epochs=0 rejected | ValidationError | |
| CV-041 | epochs=-1 rejected | ValidationError | |
| CV-042 | batch_size=0 rejected | ValidationError | |
| CV-043 | learning_rate=0 accepted | OK | |
| CV-044 | learning_rate<0 rejected | ValidationError | |
| CV-045 | valid optimizer type accepted | OK | |
| CV-046 | unknown optimizer rejected | ValidationError | |

### Combiner Config
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-050 | concat combiner accepted | OK | |
| CV-051 | tabnet combiner accepted | OK | |
| CV-052 | transformer combiner accepted | OK | |
| CV-053 | unknown combiner rejected | ValidationError | |
| CV-054 | sequence combiner accepted | OK | |
| CV-055 | comparator combiner accepted | OK | |

### Name Uniqueness
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-060 | Duplicate input names rejected | ValidationError | |
| CV-061 | Duplicate output names rejected | ValidationError | |
| CV-062 | Same name in input+output rejected | ValidationError | |
| CV-063 | Unique names accepted | OK | |

### Roundtrip
| ID | Test | Expected | Status |
|----|------|----------|--------|
| CV-070 | Config YAML roundtrip | Identical | |
| CV-071 | Config JSON roundtrip | Identical | |
| CV-072 | Config with defaults roundtrip | Defaults preserved | |

---

## Domain 2: Feature Encoding (Tier 1)

### Output Shape Correctness
| ID | Test | Expected | Status |
|----|------|----------|--------|
| FE-001 | binary passthrough shape | (batch, 1) | |
| FE-002 | number passthrough shape | (batch, 1) | |
| FE-003 | number dense shape | (batch, output_dim) | |
| FE-004 | category dense shape | (batch, embed_dim) | |
| FE-005 | category sparse shape | (batch, embed_dim) | |
| FE-006 | text stacked_cnn shape | (batch, num_filters) | |
| FE-007 | text rnn shape | (batch, hidden) | |
| FE-008 | text transformer shape | (batch, hidden) | |
| FE-009 | image stacked_cnn shape | (batch, flat_dim) | |
| FE-010 | sequence rnn shape | (batch, hidden) | |
| FE-011 | timeseries rnn shape | (batch, hidden) | |
| FE-012 | bag embed shape | (batch, embed_dim) | |
| FE-013 | set embed shape | (batch, embed_dim) | |
| FE-014 | date embed shape | (batch, embed_dim) | |
| FE-015 | h3 embed shape | (batch, embed_dim) | |
| FE-016 | vector passthrough shape | (batch, input_dim) | |
| FE-017 | vector dense shape | (batch, output_dim) | |

### Dtype Consistency
| ID | Test | Expected | Status |
|----|------|----------|--------|
| FE-020 | fp32 input produces fp32 output | float32 | |
| FE-021 | fp16 input produces fp16 output | float16 | |
| FE-022 | integer input upcast to float | float32 | |

### Batch Dimension
| ID | Test | Expected | Status |
|----|------|----------|--------|
| FE-030 | batch=1 preserves dim | (1, d) | |
| FE-031 | batch=32 preserves dim | (32, d) | |
| FE-032 | batch=1 == batch=32[0] | Exact | |

### Determinism
| ID | Test | Expected | Status |
|----|------|----------|--------|
| FE-040 | Same seed same output | Exact | |
| FE-041 | Different seed different output | Different | |
| FE-042 | Eval mode deterministic | Exact | |

### Edge Cases
| ID | Test | Expected | Status |
|----|------|----------|--------|
| FE-050 | Empty string input | Valid tensor | |
| FE-051 | Max length input | No crash | |
| FE-052 | Zero vector input | Valid output | |
| FE-053 | NaN input handled | No crash | |
| FE-054 | Single-element category | Valid embed | |

---

## Domain 3: Data Preprocessing (Tier 1)

### Normalization
| ID | Test | Expected | Status |
|----|------|----------|--------|
| PP-001 | zscore mean ≈ 0 | atol=1e-5 | |
| PP-002 | zscore std ≈ 1 | atol=1e-5 | |
| PP-003 | minmax in [0,1] | Exact | |
| PP-004 | minmax(min) = 0 | Exact | |
| PP-005 | minmax(max) = 1 | Exact | |
| PP-006 | Constant column zscore | No NaN | |
| PP-007 | Single value minmax | 0.0 | |
| PP-008 | Normalization idempotent (with fitted params) | Exact | |

### Missing Values
| ID | Test | Expected | Status |
|----|------|----------|--------|
| PP-010 | Fill with mean | Correct mean | |
| PP-011 | Fill with median | Correct median | |
| PP-012 | Fill with mode | Most frequent | |
| PP-013 | Fill with constant | Exact constant | |
| PP-014 | No missing unchanged | Exact copy | |
| PP-015 | All missing filled | No NaN remains | |
| PP-016 | Fill preserves non-missing | Exact | |

### Tokenization
| ID | Test | Expected | Status |
|----|------|----------|--------|
| PP-020 | Space tokenizer splits on spaces | Correct tokens | |
| PP-021 | Tokenize + detokenize roundtrip | Original text | |
| PP-022 | Max length truncation | len <= max_length | |
| PP-023 | Padding to max_length | len == max_length | |
| PP-024 | Pad token does not alter content | Non-pad preserved | |
| PP-025 | Empty string tokenizes to empty | [] or [PAD] | |
| PP-026 | Unicode text tokenizes correctly | Valid tokens | |

### Type Coercion
| ID | Test | Expected | Status |
|----|------|----------|--------|
| PP-030 | String "true" to binary 1 | 1 | |
| PP-031 | String "false" to binary 0 | 0 | |
| PP-032 | String "3.14" to number | 3.14 | |
| PP-033 | Int to float coercion | Exact | |
| PP-034 | Bool to int coercion | 0 or 1 | |

### Vocabulary
| ID | Test | Expected | Status |
|----|------|----------|--------|
| PP-040 | Vocab sorted by frequency | Descending freq | |
| PP-041 | max_vocab limits size | len <= max_vocab | |
| PP-042 | Unknown token maps to UNK | UNK index | |
| PP-043 | Vocab is deterministic | Same across runs | |
| PP-044 | Case sensitivity respected | Distinct entries | |

---

## Domain 4: ECD Architecture (Tier 2)

### Combiner Output Shapes
| ID | Test | Expected | Status |
|----|------|----------|--------|
| EC-001 | concat combiner output | (batch, sum(d_i)) | |
| EC-002 | tabnet combiner output | (batch, output_dim) | |
| EC-003 | transformer combiner output | (batch, output_dim) | |
| EC-004 | sequence combiner output | (batch, hidden) | |
| EC-005 | comparator combiner output | (batch, 2*d) | |
| EC-006 | tabtransformer combiner output | (batch, output_dim) | |

### Concat Combiner Properties
| ID | Test | Expected | Status |
|----|------|----------|--------|
| EC-010 | Sum of input dims = output dim | Exact | |
| EC-011 | Order-independent (permutation) | Different tensor, same info | |
| EC-012 | Single input = passthrough | Exact | |
| EC-013 | Feature slicing recovers inputs | Exact | |

### Decoder-Target Compatibility
| ID | Test | Expected | Status |
|----|------|----------|--------|
| EC-020 | binary target → sigmoid output | [0, 1] | |
| EC-021 | category target → softmax output | sum=1.0 | |
| EC-022 | number target → unbounded output | R | |
| EC-023 | sequence target → per-step logits | (batch, seq, vocab) | |

### Batch Dimension Preservation
| ID | Test | Expected | Status |
|----|------|----------|--------|
| EC-030 | Encoder preserves batch | dim(0)=batch | |
| EC-031 | Combiner preserves batch | dim(0)=batch | |
| EC-032 | Decoder preserves batch | dim(0)=batch | |
| EC-033 | Full pipeline preserves batch | dim(0)=batch | |

### End-to-End ECD
| ID | Test | Expected | Status |
|----|------|----------|--------|
| EC-040 | Single input → single output | Valid shapes | |
| EC-041 | Multi input → single output | Valid shapes | |
| EC-042 | Single input → multi output | Valid shapes | |
| EC-043 | Multi input → multi output | Valid shapes | |
| EC-044 | Mixed feature types | Valid shapes | |

---

## Domain 5: Training Determinism (Tier 2)

### Seed Determinism
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-001 | Same seed same init weights | Exact | |
| TD-002 | Same seed same loss curve | atol=1e-5 | |
| TD-003 | Same seed same final weights | atol=1e-5 | |
| TD-004 | Different seed different weights | Different | |
| TD-005 | Seed controls data shuffle | Same order | |

### Loss Properties
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-010 | Loss decreases first 10 steps | Monotonic | |
| TD-011 | Loss finite (no NaN/Inf) | All finite | |
| TD-012 | BCE loss in [0, ∞) | Non-negative | |
| TD-013 | MSE loss in [0, ∞) | Non-negative | |
| TD-014 | CE loss in [0, ∞) | Non-negative | |

### Learning Rate Effects
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-020 | LR=0 no weight change | Exact same | |
| TD-021 | Higher LR larger updates | Larger delta | |
| TD-022 | LR schedule decays | Monotonic decrease | |

### Gradient Properties
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-030 | Gradients finite | All finite | |
| TD-031 | Zero loss → zero gradients | All zero | |
| TD-032 | Frozen params zero gradients | All zero | |

### Checkpoint Fidelity
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-040 | Save + load = same weights | Exact | |
| TD-041 | Save + load = same optimizer | Exact | |
| TD-042 | Resume training = continuous | atol=1e-5 | |
| TD-043 | Checkpoint file exists | File on disk | |

### Epoch/Step Counting
| ID | Test | Expected | Status |
|----|------|----------|--------|
| TD-050 | 1 epoch = full dataset pass | Correct count | |
| TD-051 | steps_per_epoch = ceil(N/batch) | Correct | |
| TD-052 | total_steps = epochs * steps | Correct | |

---

## Domain 6: Serving Fidelity (Tier 2)

### Predict/Eval Parity
| ID | Test | Expected | Status |
|----|------|----------|--------|
| SF-001 | predict() output matches eval() | Exact | |
| SF-002 | predict() deterministic | Same output | |
| SF-003 | predict() batch = sequential | atol=1e-5 | |

### Export Parity
| ID | Test | Expected | Status |
|----|------|----------|--------|
| SF-010 | TorchScript export succeeds | No error | |
| SF-011 | TorchScript output matches | atol=1e-5 | |
| SF-012 | ONNX export succeeds | No error | |
| SF-013 | ONNX output matches | atol=1e-4 | |

### Batch Consistency
| ID | Test | Expected | Status |
|----|------|----------|--------|
| SF-020 | batch=1 matches batch=N[0] | atol=1e-5 | |
| SF-021 | Different batch sizes same result | atol=1e-5 | |
| SF-022 | Padding does not affect results | Exact for non-pad | |

### Input Validation
| ID | Test | Expected | Status |
|----|------|----------|--------|
| SF-030 | Missing required feature raises | Error | |
| SF-031 | Extra feature ignored | OK | |
| SF-032 | Wrong dtype handled | Coerced or error | |
| SF-033 | Empty input raises | Error | |

### Output Format
| ID | Test | Expected | Status |
|----|------|----------|--------|
| SF-040 | Probabilities sum to 1 | atol=1e-6 | |
| SF-041 | Binary output in [0, 1] | Bounded | |
| SF-042 | Category predictions valid | In vocab | |
| SF-043 | Number predictions finite | No NaN/Inf | |

---

## Domain 7: LLM Fine-Tuning (Tier 3)

### LoRA Properties
| ID | Test | Expected | Status |
|----|------|----------|--------|
| LF-001 | LoRA rank reduces params | r*(d_in+d_out) per layer | |
| LF-002 | LoRA A matrix shape | (r, d_in) | |
| LF-003 | LoRA B matrix shape | (d_out, r) | |
| LF-004 | LoRA B initialized to zero | All zeros | |
| LF-005 | LoRA A initialized randomly | Not all zeros | |
| LF-006 | LoRA alpha scaling correct | alpha/r | |
| LF-007 | Merged LoRA = W + B*A | atol=1e-5 | |
| LF-008 | Total trainable < 5% of base | Fraction correct | |

### QLoRA Properties
| ID | Test | Expected | Status |
|----|------|----------|--------|
| LF-010 | Base weights quantized (4-bit) | NF4 dtype | |
| LF-011 | Adapter weights fp32 | float32 | |
| LF-012 | QLoRA forward matches LoRA | atol=1e-2 | |
| LF-013 | QLoRA uses less memory | < LoRA memory | |
| LF-014 | Double quantization reduces memory | Further reduction | |

### Adapter Shapes
| ID | Test | Expected | Status |
|----|------|----------|--------|
| LF-020 | Adapter applied to attention Q | Correct shape | |
| LF-021 | Adapter applied to attention V | Correct shape | |
| LF-022 | Adapter not applied to embeddings | Unchanged | |
| LF-023 | Adapter not applied to LM head | Unchanged | |
| LF-024 | Custom target modules respected | Only specified | |

### Fine-Tuning Effects
| ID | Test | Expected | Status |
|----|------|----------|--------|
| LF-030 | Loss decreases on training data | Monotonic first N | |
| LF-031 | Only adapter params updated | Base frozen | |
| LF-032 | Gradient flows through adapters | Non-zero grads | |

---

## Results Summary

| Domain | Total | Passed | Failed | Skipped | Notes |
|--------|-------|--------|--------|---------|-------|
| Config Validation | ~50 | | | | |
| Feature Encoding | ~45 | | | | |
| Data Preprocessing | ~45 | | | | |
| ECD Architecture | ~40 | | | | |
| Training Determinism | ~40 | | | | |
| Serving Fidelity | ~30 | | | | |
| LLM Fine-Tuning | ~30 | | | | |
| **TOTAL** | **~280** | | | | |

---

## Sign-off

- [ ] All Tier 1 tests pass
- [ ] All Tier 2 tests pass
- [ ] All Tier 3 tests pass
- [ ] No undocumented behavior
- [ ] Ready for production use

**Executor:** ________________
**Date:** ________________
