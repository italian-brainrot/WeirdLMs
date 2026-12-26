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
or scaling laws.  The implementation does not yet include the proposal's full
Böhning output-head posterior, BOCPD regime mixture, RL update, or cached
full-model streaming inference.  Those remain separate experiments, not hidden
assumptions behind the reported NLL.  Muon is implemented and evaluated here,
but its benefit should be confirmed with additional seeds and larger runs.
