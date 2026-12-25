# ARC-LM batch-update audit

## What “perfect” means here

For a batch `tokens` of shape `(B,T)`, ARC-LM predicts `tokens[:,1:]` from
`tokens[:,:-1]`. With target weights `w` (mask × optional signed advantage), the
normalized objective is

```text
L = sum_t w_t * CE(t) / max(sum_t |w_t|, 1)
```

`normalize=False` instead means the unnormalized batch sum. The **reference
update** in `arc_lm.audit` is the exact autograd descent direction `-grad(L)` for
that objective and for the model's current finite `free_sweeps` computational
graph. It independently evaluates the literal trace recurrence and relaxation,
rather than calling the no-grad training methods. Thus it is exact for the
finite-sweep model; it is not a claim that a finite sweep count has reached a
true fixed point.

The training update remains the no-backprop contrastive rule. In the converged
free-phase, small-β limit it should approach this reference. At finite β and
finite nudge sweeps, the hidden/front-end deltas are approximations. The
readout deltas (`O` and optional `output_bias`) are exact local softmax updates.

Autograd is used **only** by `arc_lm.audit` and its tests, never by the trainer.

## Run an audit

From the WeirdLMs root, after `python -m pip install -e .` (or with
`PYTHONPATH=src`):

```bash
python -m arc_lm.audit \
  --checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
  --data /path/to/tinybrain_pretrain.jsonl \
  --cache-dir .arc_cache --device cuda --seq-len 33 \
  --beta .2 --free-sweeps 32 --nudge-sweeps 16 \
  --output /tmp/arc-update-audit.json
```

`--record-indices 0,100,1000` selects specific source records; otherwise a fixed
dispersed sample is used. The Python API accepts an actual batch directly:

```python
from arc_lm.audit import compare_update

result = compare_update(model, tokens, mask=mask, weights=weights)
print(result["aggregate"])
print(result["metrics"]["W"])
```

The result contains the actual `current` and `reference` update dictionaries,
per-parameter metrics, and JSON-ready aggregates. `relative_l2` is
`||current-reference|| / ||reference||`; cosine similarity is reported alongside
it. The `contrastive` aggregate covers `E,Q,P,b,W`; `readout` covers `O` and
`output_bias`.

Masks and weights accept `(B,)` (one value per sequence), `(B,1)`, `(B,T)`, or
`(B,T-1)`. This includes signed per-sequence RL advantages without a manual
expand. Invalid batch shapes are rejected. The reference supports the same
inputs and does not populate parameter `.grad` fields.

## Measured batch diagnostics

The following probe uses the canonical 50,000-step checkpoint and one fixed
packed TinyBrain batch of shape `(1,33)` (32 targets), with free/nudge sweeps
32/16 unless stated otherwise. Values are aggregate relative L2 error over
`E,Q,P,b,W`; lower is closer to the exact finite-sweep descent.

| Setting | Relative L2 |
|---|---:|
| β=0.2, two-sided | 0.00120893 |
| β=0.1 | 0.00030386 |
| **β=0.05** | **0.00008432** |
| β=0.02 | 0.00008449 |
| β=0.01 | 0.00016015 |
| β=0.005 | 0.00030580 |
| β=0.001 | 0.00139895 |
| β=0.2, 2 nudge sweeps | 0.175405 |
| β=0.2, 4 nudge sweeps | 0.033483 |
| β=0.2, 8 nudge sweeps | 0.00221064 |
| β=0.2, 16 nudge sweeps | 0.00120893 |
| β=0.2, 32 nudge sweeps | 0.00120814 |
| β=0.2, 8 free sweeps | 0.00439085 |
| β=0.2, 16 free sweeps | 0.00120721 |
| β=0.2, 64 free sweeps | 0.00120893 |
| β=0.2, one-sided | 0.0239363 |

The readout aggregate error is about `2.9e-7`, as expected for the exact local
softmax calculation. On a separate small, converged random-model probe at
β=0.001, every parameter has relative error around `1e-4` or below. These results
support three conclusions:

1. The local equations and trace adjoint are correct in the small-β/converged
   regime; there is no evidence for a wholesale sign or indexing error.
2. β=0.05 is a better *numerical* choice for this batch, but smaller β eventually
   increases float32 cancellation error. It is not automatically a better
   training hyperparameter.
3. Sixteen nudge sweeps and 32 free sweeps are adequate for this canonical
   batch; two to four nudge sweeps are not. One-sided updates have substantially
   larger finite-β bias.

### The applied update is not just the gradient delta

The audit compares `compute_update`, before optimizer operations. On the same
canonical batch, the next nominal Adam step and the configured trust caps are:

| Tensor | Parameter norm | Nominal Adam step norm | Cap | Cap active? |
|---|---:|---:|---:|---|
| `W` | 4.1083 | 0.020010 | 0.002054 (`w_trust=.0005`) | yes, 9.74× |
| `E` | 264.7046 | 0.004766 | 2.6470 | no |
| `O` | 27.4167 | 0.003501 | 0.2742 | no |
| `Q` | 93.7607 | 0.033728 | 0.9376 | no |
| `P` | 71.5880 | 0.017229 | 0.7159 | no |
| `b` | 3.2240 | 0.001282 | 0.03224 | no |
| `output_bias` | 181.3680 | 0.000224 | 1.8137 | no |

Therefore a small gradient-audit error does not imply that the applied update is
uncapped or exactly Adam on the exact likelihood gradient. Trust regions, Adam
moments, weight decay, and approximate spectral projection are separate
approximations/constraints and must be evaluated together.

## Controlled training probes

All full-eval numbers below use the same 256 fixed held-out batches (261,120
target tokens), evaluated with `arc_lm.evaluate`. “Fine-tune” starts from the
same canonical `latest.pt`, Adam moments, data stream, and RNG state. These are
research probes, not multi-seed benchmarks.

| Probe | Steps | Setting | Full-eval mean NLL |
|---|---:|---|---:|
| Fresh | 3,000 | β=0.2 | 1.961341 |
| Fresh | 3,000 | β=0.05 | 1.964333 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.0005` | 1.655613 |
| Fine-tune | 1,000 additional | β=0.05, `w_trust=.0005` | 1.655614 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.001` | 1.655882 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.002` | 1.656371 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.005` | 1.656455 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.00025` | 1.655483 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.0001` | 1.655411 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=.00001` | 1.655370 |
| Fine-tune | 1,000 additional | β=0.2, `w_trust=0` | 1.655365 |
| Fine-tune | 3,000 additional | β=0.2, `w_trust=.0005` | 1.654414 |
| Fine-tune | 3,000 additional | β=0.2, `w_trust=.0001` | **1.654199** |

The fresh and 1,000-step fine-tune β comparisons do **not** show an accuracy
benefit for β=0.05, despite its better gradient fidelity. The tighter-`W` cap
shows a small, consistent gain in this one late fine-tuning schedule, most
notably at `.0001`; zero and `.00001` are nearly tied with one another. This is
not enough evidence to replace the canonical checkpoint globally. A candidate
with the 3,000-step `.0001` schedule is retained separately as
`runs/arc-lm/tinybrain-update-ft/`; seeded replication and generation/SFT checks
are still required before calling it a new canonical model.

## Fixes made during the audit

- Added the independent finite-sweep autograd reference and per-tensor batch
  diagnostics (`arc_lm.audit`).
- Added a fixed-split evaluator with explicit historical upper-batch-median,
  conventional batch-median, token-median, first-64, and last-64 metrics
  (`arc_lm.evaluate`).
- Fixed `(B,)` per-sequence mask/weight handling and aligned devices; added shape
  validation and regression tests.
- Fixed resume so explicitly supplied update/forward hyperparameters
  (`--beta`, `--free-sweeps`, `--nudge-sweeps`, `--gain`, `--damping`,
  `--logit-scale`, `--two-sided`/`--one-sided`, and
  `--weight-clip`) are honored. Omitted flags inherit the checkpoint config.
  Shape/buffer-changing architecture options (including trace chunk size) remain
  checkpoint-defined, and explicit mismatches (including adding an output bias)
  are rejected.
- Strengthened the gradient regression test from cosine-only to relative-L2
  checks and added signed-weight, zero-mask, normalization, and evaluator tests.

## Remaining limitations

- Finite β, finite relaxation depth, float32 differencing, and warm-started
  nudged phases still make the hidden update approximate.
- Adam is a heuristic optimizer for local contrastive deltas; trust caps and
  spectral projection can change the applied direction/magnitude. `w_trust=0`
  nearly freezes `W`'s Adam step, but projection can still cause tiny drift.
- A fully masked batch has zero local deltas, but Adam momentum and projection
  are optimizer-level behavior; do not interpret that as a guarantee of a
  bitwise no-op applied step.
- The same 256 validation batches were reused to screen β and trust-region
  settings. The candidate gain is therefore a model-selection estimate; use a
  fresh held-out set and multiple seeds before final model selection.
- The known attractor rank-concentration and lack of content-based retrieval
  remain architecture issues, not problems solved by this audit.
