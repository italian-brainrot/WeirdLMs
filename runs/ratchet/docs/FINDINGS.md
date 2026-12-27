# Ratchet-LM findings

## Preserved AdamW TinyBrain run

The run used `exnivo/tinybrain-base` revision
`a2afb21de9f2c990212bc745d866cbe2878f744a` (3,013,308 records), UTF-8 byte
vocabulary 0–255 plus EOS 256, and the ARC deterministic record split with seed
1337.  The model had **2,461,256 parameters**: width 192, four layers, four
heads, FFN width 768, core feature/value width 48, 64-token Cholesky chunks,
one residual bank with decay floor 0.95, and causal attention every second
layer (two exact cores and two attention blocks).

Training used batch 8, sequence length 256, **50,000 steps / 102,000,000 target
tokens**, AdamW with learning rate 3e-4, minimum 3e-5, 2,000 warmup steps,
cosine decay, weight decay 0.1, and gradient clipping 1.0.  The training loop
took **1,229.62 seconds** (about 20m30s) on the RTX 5070 Ti.  Checkpoints and
optimizer state are local gitignored artifacts; configuration, metrics, and
JSON evaluations are versioned.

### Fixed 16-batch validation curve

These are the trainer's own fixed validation batches, not the larger shared
holdout below.

| Step | Target tokens seen | NLL | Bits/byte |
|---:|---:|---:|---:|
| 0 | 0 | 5.570722 | 8.036853 |
| 1,000 | 2,040,000 | 2.420043 | 3.491384 |
| 5,000 | 10,200,000 | 1.701299 | 2.454456 |
| 10,000 | 20,400,000 | 1.585652 | 2.287612 |
| 20,000 | 40,800,000 | 1.465658 | 2.114498 |
| 30,000 | 61,200,000 | 1.404936 | 2.026894 |
| 40,000 | 81,600,000 | 1.363854 | 1.967625 |
| 47,000 | 95,940,000 | **1.332601** | 1.922536 |
| 50,000 | 102,000,000 | 1.332787 | 1.922806 |

The best fixed-validation checkpoint was step 47,000, but the final step 50,000
checkpoint was better on the larger shared holdout and is therefore the
reported final model.

## Shared held-out comparison

`ratchet_eval.py` constructed one stream from the 256 ARC-held-out records and
evaluated the checkpoints on **256 batches × 4 sequences × 255 targets =
261,120 targets**.  All models were evaluated with the same next-token
alignment and byte vocabulary.

| Model | Parameters | NLL | Bits/byte | Perplexity |
|---|---:|---:|---:|---:|
| **Ratchet-LM + Muon, final 50k** | 2,461,256 | **1.221776** | **1.762650** | **3.393208** |
| Ratchet-LM + AdamW, final 50k | 2,461,256 | 1.306702 | 1.885173 | 3.693972 |
| Transformer + AdamW, 50k | 1,927,680 | 1.411875 | 2.036906 | 4.103644 |

The earlier 47,000-step AdamW checkpoint scored 1.310653 on the same protocol
(see `tinybrain/shared_evaluation.json`).  The Muon Ratchet's final NLL was
**0.084927 nats/target lower** than the AdamW Ratchet and **0.190100
nats/target lower** than the transformer on this exact
stream.  The AdamW Ratchet's final NLL was **0.105173 nats/target lower** than
the transformer.  Muon had a lower mean batch NLL than AdamW in **254 of 256**
paired batches (median paired improvement 0.064857 nats/batch).  All evaluated
parameters were finite.  The transformer was
re-evaluated here rather than quoting its older 254-record number (1.432798),
because this utility intentionally uses all 256 ARC-held-out records and does
not perform the BTLM overlap exclusion.  Thus the table is a valid direct
Ratchet/transformer comparison, but it is not a claim about the older BTLM
comparison protocol.

The AdamW run's final 64-byte generation sample for prompt `The mechanism is`
was:

```text
 an inequality of regular integration, researching waves of bloo
```

This is a byte-level sample, not evidence of reliable prose or downstream
instruction-following quality.

## Muon implementation and full TinyBrain run

`src/weird_lms/muon.py` implements the single-device Muon update and a hybrid
`MuonWithAuxAdam` optimizer.  Hidden matrix weights use momentum plus five
quintic Newton–Schulz iterations; embeddings, output heads, norms, and biases
use AdamW.  The implementation preserves gradients, supports higher-rank
weights by flattening them for orthogonalization, and round-trips both momentum
and Adam moments through checkpoints.  The shared trainer exposes
`--optimizer muon`, independent `--muon-lr`/`--muon-min-lr` schedules, and
`--muon-weight-decay`; the default remains AdamW.

The full Muon run used the same **2,461,256-parameter** Ratchet architecture,
TinyBrain source blob (passed explicitly as `--data` because the default HF
cache was not present), deterministic split, batch 8, sequence length 256, and
**50,000 steps / 102,000,000 target tokens** as the AdamW run.  Its settings
were Muon LR 0.005/minimum 0.0005, momentum 0.95, five NS steps, Nesterov
updates, and zero Muon matrix weight decay; auxiliary AdamW LR was 0.001 with
minimum 0.0001 and weight decay 0.1.  Warmup was 2,000 steps followed by cosine
decay, with gradient clipping 1.0.  Training took **1,649.01 seconds** (about
27m29s) on the RTX 5070 Ti.  The final fixed 16-batch validation NLL was
**1.247322**, and step 50,000 was also the best fixed-validation checkpoint.
The larger shared-holdout result is **1.221776 NLL**, reported above.

The Muon run's final 64-byte generation sample for prompt `The mechanism is`
was:

```text
 an individual success of its specific result.

**Examples: Solv
```

This is a byte-level sample, not evidence of reliable prose or downstream
instruction-following quality.

### Optimizer screens

The following screens used the same model and data split.  The 1k screens used
a 200-step warmup; the 5k screens used a 500-step warmup.  They guided the
hyperparameters but are not directly comparable to the 50k curves.  All Muon
screens used five NS steps, momentum 0.95, Nesterov updates, and the listed
weight decay.

| Steps | Optimizer / settings | Fixed-val NLL | Approx. wall time |
|---:|---|---:|---:|
| 1,000 | Muon LR 0.01, Adam LR 0.0003, Muon WD 0 | 1.930342 | 29 s |
| 1,000 | Muon LR 0.02, Adam LR 0.0003, Muon WD 0 | 1.938064 | 27 s |
| 1,000 | Muon LR 0.04, Adam LR 0.0003, Muon WD 0 | 1.989624 | 29 s |
| 5,000 | AdamW LR 0.0003, WD 0.1 | 1.655911 | 101 s |
| 5,000 | Muon LR 0.0025, Adam LR 0.0003, Muon WD 0 | 1.531711 | 170 s |
| 5,000 | Muon LR 0.005, Adam LR 0.0003, Muon WD 0 | 1.534326 | 154 s |
| 5,000 | Muon LR 0.01, Adam LR 0.0003, Muon WD 0 | 1.556992 | 146 s |
| 5,000 | Muon LR 0.02, Adam LR 0.0003, Muon WD 0 | 1.594067 | 151 s |
| 5,000 | Muon LR 0.005, Adam LR 0.001, Muon WD 0 | **1.525377** | 142 s |
| 5,000 | Muon LR 0.005, Adam LR 0.0003, Muon WD 0.1 | 1.545401 | 149 s |

Machine-readable settings and results are in
[`screen_results.json`](../tinybrain-muon/screen_results.json).

Thus the final run selected the best 5k screen (Muon LR 0.005 and auxiliary
AdamW LR 0.001), rather than assuming the reference default LR 0.02 was best
for this small model.  The final 50k comparison also changes the auxiliary LR
and Muon decay relative to the preserved AdamW run, so it should be read as a
tuned optimizer comparison, not a controlled one-variable ablation.

## BOCPD regime mixture and full TinyBrain run

`bocpd_core_chunked` implements R fresh-prior run-length conjugate cores with
prequential Gaussian predictive-likelihood weights and hazard-driven growth or
reset transitions.  A chunk's read uses the prior mixture weights; the
posterior is updated only after that chunk's targets have been observed.  The
largest run is forced to change, so the finite-R truncation does not discard
probability mass.  With `bocpd_chunk_size=1` this is token-level BOCPD.  The preserved
run uses the faster chunked approximation with transitions every 8 tokens.
The one-hypothesis path is exactly the original core.

The full run used R=2, BOCPD chunk 8, hazard 0.05 per chunk, observation
variance 0.1, and detached posterior updates.  It had the same
**2,461,256-parameter** architecture and Muon/AdamW schedules as the preserved
Muon run, processed **50,000 steps / 102,000,000 target tokens**, and took
**7,848.42 seconds** on the RTX 5070 Ti.  The final fixed 16-batch NLL was
**1.242349**, also the best checkpoint.

The fixed-validation curves show that the benefit was not uniform:

| Step | Muon Ratchet NLL | BOCPD Ratchet NLL |
|---:|---:|---:|
| 0 | 5.570722 | 5.540944 |
| 1,000 | 2.150973 | 2.008839 |
| 5,000 | 1.646467 | 1.665128 |
| 10,000 | 1.510074 | 1.528470 |
| 20,000 | 1.377532 | 1.382062 |
| 30,000 | 1.310859 | 1.311174 |
| 40,000 | 1.270561 | 1.267699 |
| 47,000 | 1.247941 | 1.245994 |
| 50,000 | 1.247322 | **1.242349** |

On the identical 256-batch/261,120-target shared holdout, the final comparison
was:

| Model | NLL | Bits/byte | Perplexity |
|---|---:|---:|---:|
| **Ratchet + BOCPD, final 50k** | **1.210308** | **1.746105** | **3.354517** |
| Ratchet + Muon, final 50k | 1.221776 | 1.762650 | 3.393208 |
| Ratchet + AdamW, final 50k | 1.306702 | 1.885173 | 3.693972 |
| Transformer + AdamW, final 50k | 1.411875 | 2.036906 | 4.103644 |

BOCPD improved on Muon by **0.011468 nats/target** and won **191/256** paired
batches.  It improved on AdamW by 0.096395 and on the transformer by 0.201568
nats/target.  All evaluated parameters were finite.  The machine-readable
comparison is [`tinybrain-bocpd/shared_evaluation.json`](../tinybrain-bocpd/shared_evaluation.json).

### BOCPD architecture screens

These matched 1,000-step screens used the same data split, 16 validation
batches, Muon settings, and a 200-step warmup/cosine schedule.  They guided
the architecture choice but are not directly comparable to the 50k curve.

| Configuration | Fixed-val NLL at 1k | Approx. wall time |
|---|---:|---:|
| Single core, chunk 64 (baseline) | 1.908465 | 33 s |
| R=1, BOCPD chunk 16 (core ablation) | 1.913690 | 91 s |
| R=4, chunk 16, noise 0.1 | 1.787731 | 93 s |
| R=4, chunk 16, noise 0.3 | 1.786310 | 92 s |
| R=4, chunk 8, noise 0.1 | 1.781242 | 174 s |
| R=4, chunk 8, noise 0.3 | 1.772016 | 161 s |
| **R=2, chunk 8, noise 0.1 (selected)** | **1.771612** | 156 s |

All screened settings and metrics are in
[`tinybrain-bocpd/screen_results.json`](../tinybrain-bocpd/screen_results.json).
The selected run is a two-regime mixture; R=1 is included as an ablation, not
as a claim that BOCPD helps merely because of extra compute.

## Full Böhning output posterior and TinyBrain run

`src/weird_lms/bohning.py` implements the centered multinomial Böhning bound
`diag(p) - pp^T <= (1/2) (I - 11^T/V)`.  For logits `z = W x`, the identifiable
contrast directions have covariance `C ⊗ A^-1`, where
`C = I - 11^T/V` and `A` is a **full shared `d × d` feature precision**.  The
implementation stores scaled natural parameters `P = A / curvature` and
`b = B / curvature`, projects out the unidentifiable class-mean direction, and
provides literal token, causal chunked, prediction, and batch/sequential update
APIs.  It is not a diagonal or low-rank output-head approximation.

There are two model modes:

- **Persistent global posterior** (`bohning_carry_state=True`): the incoming
  posterior predicts the whole training batch, then the observed targets update
  the carried `bohning_P`/`bohning_b` buffers.  Evaluation and generation do not
  update.  The default whole-batch update computes pseudo-targets at the incoming
  posterior and accumulates sufficient statistics; it is a linearized batch
  update, not an exact token-level recurrence.  `--bohning-update-chunk-size`
  recomputes them in slower sequential chunks.  Persistent decay is applied once
  per training batch.
- **Per-sequence reset** (`bohning_carry_state=False`): a fresh posterior is used
  for each sequence and the causal fixed-point Cholesky kernel supplies causal
  predictions.  Chunk size 1 is the exact streaming recurrence; larger chunks
  are approximations.  These reset ablations did not learn a useful global output
  mapping and are not the selected model.

The early `tinybrain-bohning/screens/` artifacts predate the carry-state field
and are per-sequence reset runs; reproduce them with `--no-bohning-carry-state`.
The `global-screens/decay995` artifact is a discarded early per-observation-decay
divergence (it stopped at step 600), not a valid completed screen.  The selected
persistent mode applies decay once per batch, which fixed that instability.

### Screening results

The screens used the same architecture and data split.  The 1k screens used a
200-step warmup; the 5k screens used a 500-step warmup.  They guided the final
configuration but are not directly comparable to the 50k curve.  All runs below
used no BOCPD.  Machine-readable settings and metrics for all 31 records are in
[`tinybrain-bohning/screen_results.json`](../tinybrain-bohning/screen_results.json).

| Screen | Fixed-val NLL |
|---|---:|
| Per-sequence reset, chunk 64, 3 passes (best reset ablation) | 4.178043 |
| Persistent whole batch, default, 1k | 2.044212 |
| Persistent whole batch, prior 0.1, 1k | 2.041965 |
| Persistent whole batch, decay 0.995, 1k | 2.019424 |
| Persistent whole batch, curvature 1, 1k | 2.177704 |
| Persistent whole batch, default, 5k | 1.642281 |
| Persistent whole batch, decay 0.995, 5k | 1.580536 |
| Persistent sequential update 64, 1k | 1.979746 |
| Persistent sequential update 16, 1k | 1.982958 |
| Persistent sequential update 64, 5k | 1.584420 |
| **Persistent whole batch, decay 0.995, AdamW LR 0.003, 5k** | **1.573749** |

The higher auxiliary AdamW LR helped the 5k screen.  Sequential updates gave a
small 1k improvement but did not beat the whole-batch update at 5k, so the full
run kept the simpler/faster whole-batch path.  An uncertainty screen of the 5k
persistent model found temperature 1.0 optimal and no meaningful improvement
from variance scaling; no posterior-predictive correction was added.

### Full 50k protocol and fixed-validation curve

The full run used **2,461,256 parameters**, batch 8, sequence 256, and
**50,000 steps / 102,000,000 target tokens** on the same TinyBrain blob and ARC
split as the preserved runs.  It used persistent whole-batch Böhning updates,
prior precision 1, curvature 0.5, decay 0.995 per training batch, Muon LR 0.005
(minimum 0.0005), momentum 0.95, five NS steps, zero Muon weight decay, and
auxiliary AdamW LR 0.003 (minimum 0.0003) with weight decay 0.1.  Warmup was
2,000 steps, gradient clipping was 1.0, and **BOCPD was disabled**.  Training
took **1,850.45 seconds** on the RTX 5070 Ti.

| Step | Böhning NLL | Muon NLL | BOCPD NLL |
|---:|---:|---:|---:|
| 0 | 5.549076 | 5.570722 | 5.540944 |
| 1,000 | 2.248556 | 2.150973 | 2.008839 |
| 5,000 | 1.675423 | 1.646467 | 1.665128 |
| 10,000 | 1.542109 | 1.510074 | 1.528470 |
| 20,000 | 1.375808 | 1.377532 | 1.382062 |
| 30,000 | 1.315303 | 1.310859 | 1.311174 |
| 40,000 | 1.272572 | 1.270561 | 1.267699 |
| 47,000 | **1.250180** | 1.247941 | 1.245994 |
| 50,000 | 1.252561 | **1.247322** | **1.242349** |

The best fixed-validation checkpoint was step 47,000, but the final step-50,000
checkpoint was better on the larger shared holdout and is reported below.  The
step-47,000 checkpoint scored 1.227285 on that holdout ([supplementary evaluation](../tinybrain-bohning/shared_evaluation_best.json)).

### Shared held-out comparison

The final checkpoints were evaluated on the same **256 ARC-held-out records,
256 batches × 4 sequences × 255 targets = 261,120 targets**.  All evaluated
parameters were finite.

| Model | NLL | Bits/byte | Perplexity |
|---|---:|---:|---:|
| Ratchet + BOCPD, final 50k | **1.210308** | **1.746105** | **3.354517** |
| Ratchet + Muon, final 50k | 1.221776 | 1.762650 | 3.393208 |
| **Ratchet + Böhning, final 50k** | **1.225241** | **1.767649** | **3.404986** |
| Ratchet + AdamW, final 50k | 1.306702 | 1.885173 | 3.693972 |
| Transformer + AdamW, final 50k | 1.411875 | 2.036906 | 4.103644 |

Böhning was **0.003465 nats/target worse than Muon** (worse in 152/256 paired
batches) and **0.014933 worse than BOCPD** (worse in 205/256).  It was
**0.081461 better than AdamW Ratchet** and **0.186634 better than the
transformer** (better in 256/256 paired batches).  The comparison is therefore
useful evidence that the full output posterior learns, but not evidence that it
beats the preserved Muon or BOCPD models.  The auxiliary AdamW LR differs from
the preserved Muon run (0.003 versus 0.001), selected by the 5k screens, so this
is a tuned comparison rather than a controlled one-variable ablation.

The final 64-byte generation sample for prompt `The mechanism is` was:

```text
 an individual substance between the body and a series of mechan
```

This is a byte-level sample, not evidence of reliable prose or downstream
instruction-following quality.  See
[`tinybrain-bohning/full-50k/SUMMARY.md`](../tinybrain-bohning/full-50k/SUMMARY.md)
and [`tinybrain-bohning/shared_evaluation.json`](../tinybrain-bohning/shared_evaluation.json)
for the artifacts.

## Short architecture screens

These 1,000-step screens used the same data split and a 200-step warmup/cosine
schedule, so they are useful for architecture selection but are not directly
comparable to the 50,000-step curve above.

| Configuration | Fixed-val NLL at 1k | Approx. wall time |
|---|---:|---:|
| 1 bank, chunk 32, attention every 4 | 2.280361 | 53 s |
| 2 residual banks, chunk 32, attention every 4 | 2.287287 | 88 s |
| 1 bank, chunk 64, attention every 4 | 2.280218 | 34 s |
| 1 bank, chunk 64, attention every 2 | **2.231585** | 24 s |

The two-bank residual ladder was slightly worse and more expensive in this
small screen; it remains available as an ablation.  Increasing attention
frequency improved both speed and validation NLL because it replaced expensive
core blocks.  The preserved long run uses the last configuration.

## Numerical audit and limitations

`core_audit.json` records float64 static/gated chunk-versus-stream checks for
chunk sizes 1, 4, 8, and 32.  Maximum absolute errors were 2.084e-12 for
predictions, 7.672e-12 for variances, 7.105e-15 for precision state,
3.553e-15 for natural-mean state, and 6.782e-12 for information.  The
information check uses the sequential predictive pivots
`0.5 * sum(log1p(variance / rho))`.

These are one-seed, small byte-level corpus results.  They do not establish
streaming/continual-learning superiority, long-context associative recall,
or scaling laws.  The BOCPD run uses chunk-level transitions (8 tokens), not
the exact token-level recurrence; chunk size 1 is available for the latter at
substantially higher cost.  The implementation still does not include the
proposal's RL-specific unified update or cached full-model streaming inference.
Those remain separate experiments, not hidden assumptions behind the reported
NLL.  The full Böhning output posterior is implemented and evaluated above; its
whole-batch/chunked online approximations and one-seed results should be
confirmed with additional seeds and larger runs.  Muon and chunked BOCPD are
also implemented and evaluated here.
