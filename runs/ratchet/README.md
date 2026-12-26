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
- A pre-norm RMSNorm/SwiGLU transformer trunk with RoPE and causal attention
  every `attn_every` layers (`0` gives a pure linear trunk).
- Portable checkpoints and the same resumable TinyBrain data stream, split,
  optimizer schedule, and evaluation code as the transformer baseline.

The first working version deliberately keeps an ordinary cross-entropy output
head.  The proposal's full vocabulary-sized Böhning output posterior, BOCPD
regime mixture, Muon optimizer, and RL-specific unified update are not claimed
to be implemented.  `conjugate_core_step` provides a literal streaming core
step; full-model generation still recomputes the context and does not yet have
a KV/core cache.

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
  --transformer-checkpoint runs/transformer/tinybrain/final.pt \
  --eval-records 256 --eval-batches 256 --eval-batch-size 4 \
  --seq-len 256 --device cuda \
  --output runs/ratchet/tinybrain/shared_evaluation.json
```

This evaluates both models on the same 256 ARC-held-out records and packed
stream (261,120 next-token targets).  It is a direct Ratchet/transformer
comparison; it is not the older 254-record BTLM-filtered comparison set.

## Tests

```bash
PYTHONPATH=src pytest -q tests/test_ratchet.py
PYTHONPATH=src pytest -q
```

See [findings](docs/FINDINGS.md) for the preserved training and screening
results and [the run summary](../tinybrain/SUMMARY.md) for the quick overview.
