# Transformer baseline and TinyBrain comparison

## What was run

The new baseline is a conventional, backpropagation-trained decoder-only
transformer, not another local-update architecture. It uses pre-norm residual
blocks, causal scaled-dot-product attention, GELU feed-forward layers, learned
token and position embeddings, and an untied byte output head.

| Run | Parameters / capacity | Steps | Target tokens | Training objective |
|---|---:|---:|---:|---|
| **Transformer** | 1,927,680 | 50,000 | 102,000,000 | AdamW cross-entropy |
| ARC-LM canonical | 1,902,081 | 50,000 | 102,000,000 | contrastive local updates |
| ARC-LM update-fidelity candidate | 1,902,081 | 53,000 | 108,120,000 | contrastive local updates |
| BTLM stable | 2,000 boosted trees | 1,000 | 1,020,000 | closed-form boosting |

The transformer and canonical ARC-LM run therefore have nearly matched parameter
counts (about 1.4% difference) and exactly matched target-token counts. The ARC
candidate and BTLM rows are useful references, but are not compute- or
token-matched controlled ablations.

The transformer shape is width 192, four layers, four heads, feed-forward width
768, sequence length 256, and dropout 0. Training used batch 8, AdamW
(`lr=3e-4`, minimum `3e-5`, 2,000 warmup steps, cosine decay, weight decay 0.1,
gradient clipping 1.0), seed 1337, and the ARC-LM packed data stream. The training
loop took 285.8 seconds on an RTX 5070 Ti.

## Shared held-out evaluation

All rows below use the same UTF-8 byte tokenizer and the same 256 packed
validation batches (batch size 4, sequence length 256), totaling **261,120
next-token targets**. NLL is mean negative log-likelihood per target, reported
as nats/byte following the existing byte-level pipelines; EOS is included as a
target, and bits/byte is NLL divided by `ln(2)`.

| Model | NLL | Bits/byte | Perplexity | Median batch NLL |
|---|---:|---:|---:|---:|
| **Transformer, 50k** | **1.432798** | **2.067090** | **4.190407** | 1.377668 |
| ARC-LM update-fidelity candidate, 53k | 1.673585 | 2.414472 | 5.331244 | 1.612143 |
| ARC-LM canonical, 50k | 1.678182 | 2.421105 | 5.355812 | 1.612449 |
| BTLM stable, 1k | 2.360815 | 3.405936 | 10.599583 | 2.229419 |

At the matched 102M-token point, the transformer's NLL is **0.245384 nats/byte
lower** than canonical ARC-LM. All model parameter tensors were finite in the
comparison.

### Why this is a genuinely held-out set

The source is TinyBrain revision
`a2afb21de9f2c990212bc745d866cbe2878f744a` (3,013,308 JSONL records). ARC-LM and
the transformer use the deterministic ARC split with seed 1337 and 256 reserved
records. BTLM's original random-access stream used a different split, so simply
using either old validation set would not be fair.

The comparison replays BTLM's fresh 1,000-step training batches and its fixed
training-time validation batches. It read 4,311 distinct training records and
16 validation records (4,327 total). Two of the 256 ARC-validation records were
among the training reads (none of the 16 validation reads overlapped):

```text
2014977
2424794
```

Those two records are removed. The remaining **254 records** are held out from
the transformer and canonical/candidate ARC-LM runs by the ARC split, and from
BTLM by the combined training/validation replay check. The evaluation stream is then generated once and shared
by every model. `comparison.json` contains the excluded IDs and SHA-256 hash
`b8395359bb87ea1eb20bec78f90bf148087e1569c0e1a7415260ac6cbbbe070b` for the
exact evaluation index array.

BTLM exposes observed-token log probabilities rather than vocabulary logits;
the comparison evaluates `-score(tokens)[:, 1:]` directly. ARC-LM and the
transformer use cross-entropy on next-token logits. As correctness checks, the
new BTLM loop reproduced its published 64-batch NLL within `1.1e-10`, and the new
ARC loop matched the existing ARC evaluator exactly on a probe. A zero-additional-step
resume of the transformer checkpoint also reproduced every model tensor exactly
(maximum difference 0) and preserved its AdamW state.

These shared-set numbers intentionally differ from the older run-specific
logged values. For example, BTLM's original 64-batch evaluation was 2.188344,
whereas its new shared-set result is 2.360815; the evaluation records and packing
differ. The old artifacts have not been rewritten.

## Transformer training curve

The following are the trainer's 16-batch fixed validation results (not the
larger shared comparison above):

| Step | Target tokens | Validation NLL | Bits/byte |
|---:|---:|---:|---:|
| 0 | 0 | 5.570811 | 8.036981 |
| 1,000 | 2,040,000 | 2.756799 | 3.977221 |
| 5,000 | 10,200,000 | 2.151884 | 3.104512 |
| 10,000 | 20,400,000 | 1.800232 | 2.597186 |
| 20,000 | 40,800,000 | 1.605268 | 2.315912 |
| 30,000 | 61,200,000 | 1.527095 | 2.203132 |
| 40,000 | 81,600,000 | 1.479503 | 2.134471 |
| **50,000** | **102,000,000** | **1.433757** | **2.068475** |

The best validation checkpoint is the final step. The complete per-100-step
training log and per-1,000-step validation history are in `metrics.jsonl`.

## DeltaLM is separate, not silently ranked

The migrated DeltaLM artifacts use the cached BERT tokenizer (30,522 tokens),
a 33.55M-token prepared random slice, and packed BERT sequences. Their reported
final validation NLL is 6.076685 (best 6.050504) on that different objective and
validation set. The original DeltaLM implementation and conventional
`base_tinybrain` checkout are not present in this repository, so they were not
re-evaluated here. DeltaLM's numbers are therefore **not** included in the
byte-NLL table above; comparing 6.08 BERT-token NLL with 1.43 byte NLL would be
meaningless.

## Interpretation and limitations

- On this small byte-level TinyBrain setup, the conventional transformer is the
  strongest of the evaluated checkpoints by held-out NLL, including against the
  nearly parameter- and token-matched canonical ARC-LM run.
- This is one seed and one training schedule. It does not establish scaling
  laws, compute optimality, or superiority under equal wall-clock/compute for
  every architecture.
- BTLM saw only about 1% as many target tokens as the transformer; the ARC
  candidate saw about 6% more. Those rows should not be read as controlled
  architecture ablations.
- The run covers a small fraction of the 8.15 GB corpus, not a full epoch, and
  does not evaluate downstream SFT/RL tasks.
- A 64-byte sample from `The mechanism is` was:

  ```text
   an inequality of Materials in Button, researchers who distinct
  ```

  It is more language-like than some earlier samples but is not reliable prose;
  byte-level pretraining quality and generation quality remain different claims.

Reproduction commands and checkpoint/resume rules are in
[`../README.md`](../README.md); machine-readable results are in
`../tinybrain/comparison.json`.
