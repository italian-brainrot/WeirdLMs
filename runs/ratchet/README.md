# Ratchet-LM

The reusable implementation is in `src/weird_lms/ratchet.py`; training and
shared evaluation are in `ratchet_train.py` and `ratchet_eval.py`.

## What is implemented

- Exact finite-state Bayesian linear-regression cores with optional precision
  decay.  The chunked Cholesky kernel is algebraically equivalent to the
  literal per-token recurrence; it is not a delta-rule approximation.
- Causal predictions, predictive variances, carried precision/natural-mean
  state, and log-determinant information accounting.
- Optional residual timescale banks and an optional uncertainty gain hook.
- Optional chunked BOCPD regime mixtures: R fresh-prior run-length cores,
  predictive-likelihood posterior updates, hazard-driven growth/change
  transitions, and causal prior-weight mixing.  `bocpd_regimes=0` preserves
  the original single-core path; `bocpd_chunk_size=1` gives token-level BOCPD.
- A pre-norm RMSNorm/SwiGLU transformer trunk with RoPE and causal attention
  every `attn_every` layers (`0` gives a pure linear trunk).
- Portable checkpoints and the same resumable TinyBrain data stream, split,
  and evaluation code as the transformer baseline, with configurable optimizer
  schedules.
- Single-device hybrid Muon/AdamW optimization: momentum and five
  Newton–Schulz iterations for hidden matrices, with AdamW for embeddings,
  output heads, norms, and biases.  The implementation is in
  `src/weird_lms/muon.py` and is selectable with `--optimizer muon`.

The output head deliberately remains an ordinary cross-entropy head.  The
proposal's full vocabulary-sized Böhning output posterior and RL-specific
unified update are not claimed to be implemented.  `conjugate_core_step`
provides a literal streaming core step; full-model generation still recomputes
the context and does not yet have a KV/core cache.

## BOCPD regime mixture

`bocpd_core_chunked` implements the proposal's R run-length hypotheses with
independent fresh-prior `(P, b)` conjugate cores.  At each BOCPD chunk, the
model reads the **prior** weighted mixture, then scores every hypothesis by the
product of its Gaussian predictive densities for the observed core targets.
Growth moves run length `r -> r+1` with probability `1-hazard`; a change starts
a fresh run zero.  The largest run is forced to change, making the finite-R
truncation explicit.  The read never uses the current or future chunk's
targets to choose its weights.  Larger chunks resolve changes at chunk
boundaries; `bocpd_chunk_size=1` is the exact token-level recurrence.

The BOCPD posterior is detached by default (`--bocpd-detach-weights`), which
keeps the discrete online update stable while gradients still flow through the
core solves.  `--no-bocpd-detach-weights` enables the fully differentiable
posterior path; its zero-probability logarithm is numerically guarded.
Diagnostics in `return_aux=True` include prior regime weights, final posterior,
expected run length, boundary change probabilities, mixed variance, and
information.  The one-hypothesis path is regression-tested to be identical to
the original core.

The preserved 50k TinyBrain run uses **R=2, BOCPD chunk 8, hazard 0.05 per
chunk, and observation variance 0.1**, with the same Muon/AdamW schedules as
`runs/ratchet/tinybrain-muon`.  It reached **1.242349** fixed-validation NLL
and **1.210308** on the shared 256-batch/261,120-target holdout, versus
**1.247322** and **1.221776** for the preserved Muon run.  See
[`tinybrain-bocpd/SUMMARY.md`](tinybrain-bocpd/SUMMARY.md) and
[`docs/FINDINGS.md`](docs/FINDINGS.md) for the full comparison and limitations.

### BOCPD reproduction

```bash
PYTHONPATH=src python -m weird_lms.ratchet_train \
  --output-dir runs/ratchet/tinybrain-bocpd --steps 50000 \
  --batch-size 8 --seq-len 256 --d-model 192 --n-layers 4 --n-heads 4 \
  --d-ff 768 --d-head 48 --d-value 48 --chunk-size 64 --n-banks 1 \
  --bank-rho-min .95 --attn-every 2 --device cuda \
  --optimizer muon --muon-lr .005 --muon-min-lr .0005 \
  --muon-weight-decay 0 --muon-momentum .95 --muon-ns-steps 5 \
  --lr .001 --min-lr .0001 --warmup-steps 2000 --weight-decay .1 \
  --grad-clip 1 --eval-records 256 --eval-batches 16 --eval-batch-size 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 100 \
  --generate-tokens 64 --bocpd-regimes 2 --bocpd-chunk-size 8 \
  --bocpd-hazard .05 --bocpd-noise-var .1
```

On the shared GPU, prefix the command with `~/Projects/basalt-unload/basalt-gpu`
as above.  Resume with the same BOCPD arguments and `--resume` checkpoint;
architecture changes are rejected rather than silently applied to old state.

## Muon optimizer

Muon applies SGD momentum to a matrix gradient and approximately orthogonalizes
that update with the quintic Newton–Schulz iteration.  The local implementation
uses bfloat16 for CUDA floating-point matrices, restores the parameter dtype for
the update, and includes the reference shape-aware spectral-norm scaling.  It
does not mutate the gradient.  Embeddings and the final `head` are kept in the
AdamW group, as recommended for input/output layers; all other matrix weights
use Muon.  Both groups have independent warmup/cosine schedules and are saved
in the same resumable checkpoint.

The preserved Muon run used matrix LR **0.005** (minimum 0.0005), auxiliary
AdamW LR **0.001** (minimum 0.0001), momentum **0.95**, five NS steps, Nesterov
updates, and zero Muon matrix weight decay.  The auxiliary AdamW weight decay
was 0.1.  From the repository root:

```bash
PYTHONPATH=src python -m weird_lms.ratchet_train \
  --output-dir runs/ratchet/tinybrain-muon --steps 50000 \
  --batch-size 8 --seq-len 256 --d-model 192 --n-layers 4 --n-heads 4 \
  --d-ff 768 --d-head 48 --d-value 48 --chunk-size 64 --n-banks 1 \
  --bank-rho-min .95 --attn-every 2 --device cuda \
  --optimizer muon --muon-lr .005 --muon-min-lr .0005 \
  --muon-weight-decay 0 --muon-momentum .95 --muon-ns-steps 5 \
  --lr .001 --min-lr .0001 --warmup-steps 2000 --weight-decay .1 \
  --eval-records 256 --eval-batches 16 --eval-batch-size 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 100 \
  --generate-tokens 64
```

On a GPU shared with the local inference server, prefix the command with
`~/Projects/basalt-unload/basalt-gpu` as described below.  Resume with the same
`--optimizer muon` and schedule arguments; the trainer rejects accidental
optimizer-type mismatches.  See [`docs/FINDINGS.md`](docs/FINDINGS.md) for the
short learning-rate screens and the measured 50k result, and
[`tinybrain-muon/screen_results.json`](tinybrain-muon/screen_results.json) for
the machine-readable screen settings and metrics.

### Decay convention and numerical guard

For each token, prediction is made **before** the update:

```text
prediction = phi @ inv(P) @ b
P <- rho * P + phi phi^T
b <- rho * b + phi val^T
```

Within a chunk, `g_t = prod(rho[:t+1])`, `psi = phi / sqrt(g_t)`, and
`vtilde = val / sqrt(g_t)`.  The raw `phi` is used as the prediction query;
using `psi` there as well is a common source of the gated prediction mismatch.
The strictly-lower mask is applied **after** the triangular solve.

A zero decay makes the precision singular after a rank-one update, so the exact
whitened-Cholesky representation requires `rho > 0`.  Configurations therefore
use positive decay floors.  For very small positive floors, the memory layer
shortens the chunk partition to keep cumulative whitening factors bounded;
this does not change the recurrence.

## Core audit

```bash
PYTHONPATH=src python -m weird_lms.ratchet_core_audit \
  --output runs/ratchet/tinybrain/core_audit.json
```

The float64 audit compares static and gated streams, chunk sizes 1/4/8/32,
predictions, variances, carried state, and information against a literal
streaming loop.  The preserved run's maximum absolute errors were:

| Quantity | Maximum error |
|---|---:|
| predictions | 2.084e-12 |
| predictive variances | 7.672e-12 |
| precision state | 7.105e-15 |
| natural-mean state | 3.553e-15 |
| log-determinant information | 6.782e-12 |

The information identity checked is
`0.5 * sum(log1p(predictive_variance / rho))` over tokens.

## Train on TinyBrain

Use a PyTorch-enabled Python environment (the preserved run used conda
`pytorch314`) and the local `exnivo/tinybrain-base` cache.  From the repository
root:

```bash
PYTHONPATH=src python -m weird_lms.ratchet_train \
  --output-dir runs/ratchet/tinybrain --steps 50000 \
  --batch-size 8 --seq-len 256 \
  --d-model 192 --n-layers 4 --n-heads 4 --d-ff 768 \
  --d-head 48 --d-value 48 --chunk-size 64 \
  --n-banks 1 --bank-rho-min .95 --attn-every 2 \
  --lr .0003 --min-lr .00003 --warmup-steps 2000 \
  --weight-decay .1 --grad-clip 1 \
  --eval-records 256 --eval-batches 16 --eval-batch-size 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 100 \
  --device cuda --generate-tokens 64
```

If the dataset is not in the default Hugging Face cache, pass `--data` with the
JSONL path or set `HF_HOME`.  On a GPU shared with the local inference server,
use the blocking helper as in the other run guides:

```bash
PYTHONPATH=src ~/Projects/basalt-unload/basalt-gpu \
  python -m weird_lms.ratchet_train [the arguments above]
```

`--steps` is the total target step when resuming.  Keep the dataset, batch and
sequence sizes, seed, split, and learning-rate schedule arguments unchanged;
the trainer checks the data signature and model shape.  Checkpoints contain
model/optimizer state, packed-stream state, data signature, and Torch RNG
state.

## Shared evaluation

```bash
PYTHONPATH=src python -m weird_lms.ratchet_eval \
  --ratchet-checkpoint runs/ratchet/tinybrain/final.pt \
  --ratchet-checkpoint runs/ratchet/tinybrain-muon/final.pt \
  --ratchet-checkpoint runs/ratchet/tinybrain-bocpd/final.pt \
  --transformer-checkpoint runs/transformer/tinybrain/final.pt \
  --eval-records 256 --eval-batches 256 --eval-batch-size 4 \
  --seq-len 256 --device cuda \
  --output runs/ratchet/tinybrain-bocpd/shared_evaluation.json
```

Repeat `--ratchet-checkpoint` to evaluate any number of Ratchet runs on the
same stream.  With one checkpoint the output key remains `ratchet`; with
multiple checkpoints, keys are the checkpoint parent directory names.  The
preserved comparison evaluates all four models on the same 256 ARC-held-out
records and packed stream (261,120 next-token targets).  It is a direct
Ratchet/transformer comparison; it is not the older 254-record BTLM-filtered
comparison set.

## Tests

```bash
PYTHONPATH=src pytest -q tests/test_ratchet.py tests/test_bocpd.py
PYTHONPATH=src pytest -q
```

See [findings](docs/FINDINGS.md) for the preserved training, optimizer screens,
and comparison results.  Quick overviews are available for the
[AdamW run](tinybrain/SUMMARY.md), [Muon run](tinybrain-muon/SUMMARY.md),
and [BOCPD run](tinybrain-bocpd/SUMMARY.md).
