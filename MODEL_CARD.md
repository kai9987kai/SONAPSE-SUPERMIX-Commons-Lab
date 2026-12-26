# Model card · COMMONS byte GRU

The model learns UTF-8 byte continuation from short independent spans. It is a CPU research object for controlled training and storage experiments. Generated text may be repetitive, invalid UTF-8, implausible or copied. It cannot serve as an instruction assistant or a source of grounded claims. The library uses a separate retrieval engine.

## Live training

The local CPU command uses the same width-96 model and probe mechanism as the study. A paired run trains two separate models from matching initial tensors. Its INT8 button saves the current candidate at a completed block. Treat real-data exports and model-generated text as private pending review. Optimizer history remains in the local checkpoint.

The browser-only trainer in `web/learn.js` creates a smaller, width-24 tied byte GRU with 9,768 trainable scalars. It uses Float64 arrays, full backpropagation through 128 targets and AdamW. The model learns from the embedded synthetic library, with eight separate probe documents per domain. It starts from a seeded initialization each time. The bundled C-7 weights belong to the **Model bench**. The browser trainer never loads them. A three-step comparison against an independent PyTorch float64 graph checks loss, derivatives, clipped gradient norm and every updated scalar. See [the training guide](docs/LIVE.md).

## Tensor inventory

| Tensor | Shape | Parameters |
|---|---|---:|
| embedding.weight | 257 × 96 | 24,672 |
| gru.weight_ih_l0 | 288 × 96 | 27,648 |
| gru.weight_hh_l0 | 288 × 96 | 27,648 |
| gru.bias_ih_l0 | 288 | 288 |
| gru.bias_hh_l0 | 288 | 288 |
| Total |  | 80,544 |

Vocabulary outcomes are 0–255. Embedding row 256 marks a document start. The output projection uses rows 0–255, transposed, with no head bias. The embedding is initialized with standard deviation 0.10, other parameters with PyTorch's seeded GRU defaults. Use no dropout, one recurrent layer and zero initial state per window. The optional two-layer, width-320 model has 1,314,880 trainable parameters. Its compressed storage target is 5 MiB. Estimate with `--large` before considering training. The v1 experiment and browser use width 96 only.

Eight 128-target windows make one AdamW update (1,024 predicted bytes), learning rate 0.003 throughout, betas 0.9 and 0.999, epsilon 1e-8 and weight decay 0.01. The global gradient cap is 1.0. Loss is mean natural-log cross entropy for optimization, converted to bits for per-window logging. Non-finite losses, gradients and probe values fail the run. The model, optimizer, CPU RNG, selector, queue identities and cursors, buffer and journal prefix are retained only in trusted local checkpoints. Do not open third-party training checkpoints.

## Portable file layout

`COMMONS1` (8 ASCII bytes), unsigned little-endian 32-bit UTF-8 header length, compact JSON header (≤16 KiB), concatenated payload, then a 32-byte SHA-256 of everything preceding it. Total reader limit 8 MiB. All offsets count from the payload start. The reader permits only the specific layer shapes, contiguous offsets, length, vocabulary, tied head, gate order and reset convention. There is no executable deserialization. Digests are integrity checks, not signatures.

- Tensor order is the table above, adding the same four GRU tensors for layer 1 only in the larger Python variant. Biases are always little-endian FP32. The embedding is stored once. Floating matrices use row-major little-endian FP32 with no scales.
- For quantized matrices write one little-endian FP32 scale per row, then integer data in row order. Divide peak absolute value by 127 or 7, assigning 1 to an all-zero row. Divide by scale, round to nearest with ties to even, then clip to ±127 or ±7. INT8 stores signed bytes. INT4 stores the low nibble first in two's complement. Subtract 16 for codes ≥8. The most negative code in either format is reserved. Zero-pad an unmatched high nibble.
- Mixed storage begins with INT4 matrices. At each round measure the train calibration macro BPB recovery from upgrading each feasible full matrix to INT8. Greedily take the largest positive recovery per extra serialized byte. Ties follow tensor order. Stop if no improving upgrade fits. The cap is floor(0.75 × full INT8 file bytes), including metadata, scales, biases and footer. Record the smallest size and feasibility.
- Reload exports in a fresh interpreter and compare all logits, hidden states and 24 greedy continuation bytes to pre-serialization dequantized arrays. Browser reference uses the same reset, update and new gates. The candidate applies reset after the hidden affine including its bias. The new hidden state is candidate + update × (old − candidate). Target absolute error is 1e−4 with exact greedy agreement on the fixed trace. No near-tie exemptions were applied.
- Runtime trace error refers to matched tensors. Quantization loss is development BPB relative to the same original FP32 checkpoint. Latency is median time per byte across three 32-byte greedy Python runs after load. Resident peak includes the interpreter and tensor library. Stored size does not imply a latency improvement.
- Prompts start with marker 256 and permit up to 2,048 UTF-8 bytes, then up to 512 new bytes. Temperature zero is greedy. Positive temperature applies softmax on the highest k logits and samples from an independently seeded stream. The browser uses its own seeded generator. Cross-engine equality is tested for logits, hidden states and greedy bytes only. Both readers report the raw hex and invalid-byte share. The invalid count covers every byte outside a well-formed sequence, including truncated trailing bytes. A valid encoded replacement character counts as valid. Decode complete buffers with replacement for display.

Fixture files are original demonstration assets. Real pilot weights are local, unreviewed research outputs. Reuse requires a separate review of source terms and model behavior. No model weights from other projects were loaded.

## Actual pilot continuations

The following 96-byte continuations come from the pilot C INT8 file in the clean Python reader at seed 19, temperature 0.75 and top-k 16. The prompts were written for this study. The sampled bytes below are uncorrected. The measured greedy run from “A small machine” repeated the four-byte sequence ` the` 24 times. This repetition and the invented word fragments illustrate the gap between learning byte regularities and writing reliable text.

**Prompt “Fold the paper and”** · 0 invalid bytes

```text
 bersicat to sicality and wat in the publoul in instant, a stuncication. Indmans alle sourmat ax
```

**Prompt “When the parser reads”** · 0 invalid bytes

```text
 coltion sers for for the with the funemed a mat it intt to desssent thar tow to to the the cann
```

**Prompt “On the gallery wall”** · 0 invalid bytes

```text
y ato for as to that in that a deat mefurnes the furcutuine stascus and meapy are for sucteres g
```
