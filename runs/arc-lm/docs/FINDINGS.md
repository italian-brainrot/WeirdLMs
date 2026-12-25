# TinyBrain pretraining findings

## Current canonical checkpoint

The current pretraining artifact is:

- `runs/arc-lm/tinybrain-pretrained/final.pt` — step 50,000, model weights for inference/SFT;
- `runs/arc-lm/tinybrain-pretrained/latest.pt` — the same step with Adam moments and the exact data-stream/RNG state for further training;
- `runs/arc-lm/tinybrain-pretrained/metrics.jsonl` — the segmented training/validation log;
- `runs/arc-lm/tinybrain-pretrained/summary.json` — model, data, and evaluation metadata.

The run uses the locally cached [`exnivo/tinybrain-base`](https://huggingface.co/datasets/exnivo/tinybrain-base)
dataset, revision `a2afb21de9f2c990212bc745d866cbe2878f744a` (3,013,308 JSONL
records, 8,151,321,667 bytes). The tokenizer is UTF-8 bytes with IDs 0–255 and
EOS ID 256. Training used 50,000 steps × 8 sequences × 255 targets =
**102,000,000 target tokens**. This is a small fraction of the full dataset, not
a full epoch or a production LLM.

| Property | Value |
|---|---:|
| Width / attractor depth | 256 / 4 |
| Fixed poles | 10 (`--pole-set rich`) |
| Parameters | 1,902,081 |
| Optimizer | adaptive contrastive updates (Adam moments), resumable |
| Batch / sequence length | 8 / 256 |
| Validation records reserved | 256, disjoint from training |
| Final evaluation | 256 fixed batches, 261,120 target tokens |
| Mean validation NLL | **1.657820** |
| Median batch NLL | 1.616342 |
| First-64-batch NLL (comparison set) | **1.583546** |
| Model/optimizer finite check | passed |
| Checkpoint SHA-256 | `707016b4f376ba9e00fc436c6c9ae21ac70b19d4fa6b09aa793ffbec3ef8d9fe` |

The evaluation batches are fixed across checkpoints. The first 64 batches are
the comparison set used in the ablation table below; the full 256-batch number
is the more conservative final estimate. The final 16-batch training-log NLL was
1.687857, but that smaller, noisier eval is not the headline result.

### Generation caveat

The checkpoint is useful as a pretrained starting point, but it is **not yet a
coherent general-purpose text generator**. For example, greedy decoding from
`The mechanism is` produces repetitive text such as:

```text
 a several and the state a sense of the second of the second of
```

Sampling at temperature 0.7 produces more varied word fragments but still not
reliable prose. The fixed linear front-end has no content-based retrieval or
attention, and the small model has seen only a small fraction of TinyBrain.
These limitations are expected and should be addressed before interpreting the
checkpoint as an SFT/RL result rather than a pretraining checkpoint.

## Update-audit candidate

The batch-update investigation is documented in [UPDATE_AUDIT.md](UPDATE_AUDIT.md).
It includes an independent autograd reference for each parameter, β/relaxation
sweeps, and matched optimizer probes. A separate candidate is preserved at
`runs/arc-lm/tinybrain-update-ft/`: 53,000 total steps (3,000 additional steps),
β=0.2, and `w_trust=0.0001`. On the same 256-batch evaluator it reaches mean NLL
**1.654199** and first-64 NLL **1.579671**, versus **1.657820** and **1.583546**
for the unextended canonical checkpoint. This is a small, single-schedule gain;
the candidate is not silently promoted over the canonical checkpoint pending
seeded replication, a fresh held-out evaluation, and SFT/generation evaluation.

## What changed in this session

1. **Fixed a zero-norm trust-region bug.** The legacy cap was
   `trust * ||parameter||`. Since `b` starts at zero, its cap was permanently
   zero and every `db` update was discarded. The old checkpoints confirm that
   `b` remained exactly zero. The cap now has an absolute floor for zero/small
   tensors, with a regression test.
2. **Added an optional readout bias.** The model previously had no output
   logit bias. A training-only, smoothed byte-unigram estimate from 4,096 random
   training records initializes it; validation records are excluded. The bias
   has an exact local softmax update and is outside the symmetric attractor.
   A sampled prior had entropy about 3.34 nats versus 5.55 for a uniform
   257-way distribution.
3. **Added resumable adaptive contrastive updates.** `apply_adam_update`
   normalizes the same local descent deltas with first/second moments; it does
   not construct an autograd graph. The actual step is trust-capped, with a
   separate tighter cap for `W` to protect the attractor. Adam state is saved
   in checkpoints and checked on resume.
4. **Added a rich fixed-pole basis.** Four poles at π/2 and π complement the
   original low-frequency basis. This gave a repeatable early and large-eval
   improvement without changing the fixed-trace/adjoint learning rule.
5. **Made generation share training paths.** Generation now calls the same
   `drive()` and `readout()` methods as training, including optional output
   bias. Validation batch size is independent of training batch size, allowing
   fair batch-size ablations.

## Controlled results

All NLL values in the first table are byte-level cross-entropy on the same
64-batch comparison set (65,280 target tokens), unless noted otherwise.

| Checkpoint / configuration | Steps | Batch | Poles | NLL |
|---|---:|---:|---|---:|
| Historical `tinybrain-lr02` | 20,000 | 4 | default | 1.834752 |
| Default poles + Adam + prior | 20,000 | 4 | default | 1.804405 |
| Rich poles + Adam + prior | 20,000 | 4 | rich | 1.799326 |
| Rich poles, longer batch-4 run | 50,000 | 4 | rich | 1.646180 |
| Rich poles, batch-8 schedule | 25,000 | 8 | rich | 1.635442 |
| Batch-8 low-LR fine-tune | 35,000 | 8 | rich | 1.600375 |
| **Canonical batch-8 fine-tune** | **50,000** | **8** | **rich** | **1.583546** |

On the full 256-batch evaluation, the preserved checkpoints improved
monotonically:

| Step | Mean NLL |
|---:|---:|
| 25,000 | 1.707760 |
| 35,000 | 1.673041 |
| 50,000 | **1.657820** |

The final schedule was:

```text
fresh batch-8 run:       10,000 steps at adam_lr=0.001
fine-tune segment:       15,000 steps at adam_lr=0.0003
fine-tune segment:       10,000 steps at adam_lr=0.0001
fine-tune segment:       15,000 steps at adam_lr=0.00005
```

Each segment resumes the preceding model, Adam moments, data stream, and RNG
state. `--steps` is the total target step. The exact commands are in
[TRAINING.md](TRAINING.md).

### Architecture and update probes

- **Rich poles helped:** at 3,000 steps, the 16-batch NLL was 2.09248 with rich
  poles versus 2.11889 with the default basis; on the 64-batch set the
  corresponding values were 1.99110 and 2.01940.
- **Batch 8 was the best tested trade-off:** at the same 3.06M target tokens,
  batch 8 reached 2.08717 NLL on the 16-batch eval, versus 2.09248 for batch 4
  and 2.10994 for batch 16. Batch 8 was also faster in wall-clock time.
- **Width 384 was not adopted:** at 5,000 steps it gave 2.04084 versus 2.04943
  for width 256 on the 16-batch eval, a marginal gain for roughly 2.25× the
  compute.
- **All-layer direct drive was not adopted:** it gave 2.02305 versus 2.01940 on
  the 64-batch eval at 3,000 steps. The experimental layout was removed.
- **Zeroing the readout is invalid for this rule:** with `O=0`, the nudge and
  free phases are identical, so all hidden-layer contrastive deltas are exactly
  zero until `O` becomes nonzero. Nonzero readout initialization is required.
- **Exact SVD projection was not adopted:** a matched probe preserved `W` at
  about the same norm as power iteration (8.23 versus 8.24 at step 3,000), with
  no validation gain, while approximately doubling step cost. The fast
  power-iteration projection remains, and its approximation is documented.
- **The learned bias helps slightly:** on one 64-batch probe, resetting the
  learned bias to the initial prior changed NLL from 1.79933 to 1.80284; removing
  it entirely was much worse (2.45194).

## Numerical and resume checks

- `python -m pytest -q`: **23 tests passed**. Tests cover the chunked trace
  recurrence/adjoint, rich-pole forward execution, drive indexing, contrastive
  updates against an independent autograd reference (including scaled logits,
  output bias, signed weights, and normalization), zero-norm trust regions,
  Adam state, the zero-readout edge case, generation/forward consistency,
  tokenizer behavior, index caching, stream-state resume, and fixed-split
  evaluation metrics, and the generation CLI/package API.
- A separate β/relaxation probe found cosine similarity above 0.999 for the
  local updates against the reference gradient in the small converged regime;
  finite-β and finite-sweep error remains and is explicitly not hidden.
- Late training logs typically have `fp_residual` around `1e-7` to `1e-6`.
- Final model and Adam-moment tensors are finite. The largest final singular
  values are approximately 0.6000002 (the configured cap is 0.6, within
  power-iteration/float error).
- A zero-additional-step resume of the canonical checkpoint reproduced every
  model tensor exactly, preserved optimizer step 50,000, and inferred the rich
  pole configuration correctly. The `tinybrain-update-ft` candidate likewise
  resumed with maximum model difference 0 and optimizer step 53,000 while
  inheriting its update configuration when flags were omitted.

## Remaining limitations and next ideas

- **Attractor rank collapse:** in the canonical checkpoint, layer 1 has about
  99.7% of its `W` singular-value energy in the top singular direction, and
  layer 2 has about 87.3%. The spectral cap prevents explosion but does not
  prevent low-rank solutions. This weakens the intended deep-attractor
  interpretation even though NLL improved. Try spectral/orthogonal
  regularization, a lower-rank-preserving parameterization, or fixed random
  feedback as an ablation.
- **No content-based retrieval:** fixed poles provide convolutional memory but
  not induction/copying attention. A content-based associative-recall drive is
  the most promising way to improve generation and long-range syntax while
  retaining the fixed complex-trace front-end.
- **Finite-β/adaptive-update approximation:** Adam is a heuristic optimizer for
  local contrastive deltas, not an exact autograd gradient at finite β and
  finite relaxation depth. Recheck SFT and RL behavior before scaling it.
- **Limited data/eval coverage:** 102M training tokens and 261k evaluation
  tokens are useful research signals, but far short of a full TinyBrain epoch.
  Use a larger held-out set and downstream SFT metrics for model selection.

The earlier 20,000-step default-pole baseline and its reproduction notes are
still useful as a historical comparison; the canonical artifact above supersedes
it for further training.
