# Ludwig Module Analysis Catalog

**Date:** 2026-02-28
**Version:** Ludwig 0.10.x (latest stable)
**Repository:** https://github.com/ludwig-ai/ludwig

---

## Architecture: Encoder-Combiner-Decoder (ECD)

Ludwig's core abstraction separates ML models into three composable stages:

```
Input Features → [Encoders] → [Combiner] → [Decoders] → Output Features
     ↓                ↓            ↓            ↓             ↓
  13 types      type-specific    fusion     type-specific   loss + metrics
```

---

## 1. Feature Types (13 total)

| Feature Type | Input Encoder | Output Decoder | Default Preprocessing |
|-------------|---------------|----------------|----------------------|
| binary | passthrough, dense | binary | fill missing, bool cast |
| number | passthrough, dense | regressor | zscore/minmax norm |
| category | dense, sparse | classifier | freq-based vocab |
| bag | embed | — | tokenize + set |
| set | embed | set | tokenize + multi-hot |
| sequence | stacked_cnn, rnn, transformer | generator | tokenize + pad/truncate |
| text | bert, gpt2, t5, stacked_cnn, rnn | generator | tokenize + pad/truncate |
| timeseries | stacked_cnn, rnn, transformer | projector | interpolate + pad |
| image | stacked_cnn, resnet, vit | — | resize + normalize |
| audio | stacked_cnn, rnn | — | resample + spectrogram |
| date | embed, wave | — | parse components |
| h3 | embed | — | hex decompose |
| vector | dense, passthrough | projector | normalize |

---

## 2. Encoders

### Text Encoders
| Encoder | Architecture | Pretrained | Output Shape |
|---------|-------------|------------|-------------|
| bert | Transformer | HuggingFace | (batch, hidden) |
| gpt2 | Causal LM | HuggingFace | (batch, hidden) |
| t5 | Seq2Seq | HuggingFace | (batch, hidden) |
| stacked_cnn | Conv1D stack | No | (batch, num_filters) |
| rnn | LSTM/GRU | No | (batch, hidden) |
| parallel_cnn | Parallel Conv1D | No | (batch, num_filters*n) |
| transformer | Vanilla Transformer | No | (batch, hidden) |

### Image Encoders
| Encoder | Architecture | Pretrained | Output Shape |
|---------|-------------|------------|-------------|
| stacked_cnn | Conv2D stack | No | (batch, channels*h*w) |
| resnet | ResNet family | ImageNet | (batch, features) |
| vit | Vision Transformer | ImageNet | (batch, features) |

### Numeric/Category Encoders
| Encoder | Architecture | Output Shape |
|---------|-------------|-------------|
| passthrough | Identity | (batch, 1) or (batch, input_dim) |
| dense | FC layers | (batch, output_dim) |
| sparse | Embedding | (batch, embed_dim) |

---

## 3. Combiners

| Combiner | Input | Output | Key Property |
|----------|-------|--------|-------------|
| concat | list of (batch, d_i) | (batch, sum(d_i)) | Concatenation along feature dim |
| tabnet | list of (batch, d_i) | (batch, output_dim) | Attentive feature selection |
| transformer | list of (batch, d_i) | (batch, output_dim) | Self-attention across features |
| sequence | list of (batch, d_i) | (batch, hidden) | Sequential RNN processing |
| comparator | list of (batch, d_i) | (batch, 2*d) | Pairwise entity comparison |
| tabtransformer | list of (batch, d_i) | (batch, output_dim) | Tab-specific transformer |

**Critical invariant:** All combiners preserve batch dimension.

---

## 4. Decoders

| Decoder | Target Type | Output | Loss |
|---------|-------------|--------|------|
| binary | binary | (batch, 1) | BCE |
| classifier | category | (batch, num_classes) | Cross-entropy |
| regressor | number | (batch, 1) | MSE |
| generator | sequence/text | (batch, seq_len, vocab) | Cross-entropy |
| set | set | (batch, vocab_size) | Sigmoid CE |
| projector | timeseries/vector | (batch, output_dim) | MSE |

---

## 5. Config Schema

Ludwig uses a YAML-based declarative config:

```yaml
input_features:
  - name: text_input
    type: text
    encoder:
      type: bert

  - name: category_input
    type: category

output_features:
  - name: label
    type: category

trainer:
  epochs: 10
  batch_size: 32
  learning_rate: 0.001
  optimizer:
    type: adam

combiner:
  type: concat
```

### Config Validation Rules
1. At least one input feature required
2. At least one output feature required
3. Feature names must be unique across inputs and outputs
4. Encoder type must be compatible with feature type
5. Decoder type must be compatible with output feature type
6. Trainer parameters must be within valid ranges (epochs > 0, lr > 0, batch_size > 0)
7. Combiner type must be a recognized combiner

---

## 6. Preprocessing

| Operation | Feature Types | Parameters |
|-----------|--------------|------------|
| zscore normalization | number | mean, std |
| minmax normalization | number | min, max |
| missing value fill | all | fill_value, strategy (mean/median/mode/constant) |
| tokenization | text, sequence | tokenizer (space, bert, gpt2), max_length |
| padding | text, sequence, timeseries | max_length, pad_value |
| truncation | text, sequence | max_length |
| vocabulary build | category, text, sequence | most_frequent, max_vocab |
| image resize | image | height, width, interpolation |
| audio resample | audio | sample_rate |
| one-hot encoding | category (output) | — |
| multi-hot encoding | set, bag | — |

### Preprocessing Invariants
- zscore: output mean ≈ 0, std ≈ 1 (exact for full-batch)
- minmax: output in [0, 1]
- Padding does not alter non-pad positions
- Truncation preserves first max_length tokens
- Vocabulary is deterministic (sorted by frequency, then alphabetically)

---

## 7. LLM Fine-Tuning

Ludwig supports LLM fine-tuning with:

| Method | Base Trainable | Adapter Trainable | Memory |
|--------|---------------|-------------------|--------|
| Full fine-tune | All | — | High |
| LoRA | Frozen | rank × (d_in + d_out) | Low |
| QLoRA | Quantized (4-bit) | rank × (d_in + d_out) fp32 | Very low |
| Adapter | Frozen | bottleneck layers | Low |

### LoRA Mathematics
- Original weight: W ∈ R^(d_out × d_in)
- Low-rank decomposition: W' = W + B·A where B ∈ R^(d_out × r), A ∈ R^(r × d_in)
- Trainable params per layer: r × (d_in + d_out)
- Total reduction: r × (d_in + d_out) / (d_in × d_out)

### QLoRA Properties
- Base weights: NF4 quantized (4-bit normal float)
- Adapter weights: fp32 (full precision)
- Double quantization: quantize the quantization constants
- Paged optimizers: offload optimizer states to CPU

---

## 8. Training

| Component | Purpose |
|-----------|---------|
| Trainer | Main training loop, epoch/step management |
| Optimizer | Adam, AdamW, SGD, RMSprop |
| LR Scheduler | linear, exponential, cosine, reduce_on_plateau |
| Early Stopping | patience-based on validation metric |
| Checkpointing | Save/load model state at intervals |

### Training Invariants
- Same seed + same data + same config = same final weights (determinism)
- Loss decreases over first N steps (given reasonable LR)
- LR=0 means weights unchanged after training step
- Checkpoint load produces identical model state

---

## 9. Serving

| Mode | API | Consistency Claim |
|------|-----|-------------------|
| model.predict() | Python | Reference output |
| model.evaluate() | Python | predict() + metrics |
| TorchScript export | .pt file | predict() parity |
| REST API | /predict endpoint | predict() parity |

### Serving Invariants
- predict(batch) == [predict(x) for x in batch] (within fp tolerance)
- evaluate().predictions == predict() (exact)
- TorchScript output == predict() (within fp tolerance)
