# Long-context quality and training throughput

This run tests the preserved 256-token checkpoints at longer contexts and
measures training throughput on an RTX 5070 Ti Laptop GPU (12 GiB).  It is a
small, one-seed screening experiment, not a scaling-law or downstream
reasoning evaluation.

## Models and protocol

- **Transformer:** the preserved 50k TinyBrain checkpoint, with its learned
  absolute position table linearly interpolated to the requested context
  length.  A fresh position table is not silently treated as pretrained.
- **Ratchet-Muon:** `runs/ratchet/tinybrain-muon/final.pt`, the best preserved
  no-BOCPD, ordinary-cross-entropy Ratchet checkpoint.  Its RoPE tables are
  extended to the requested context length.
- **Ratchet-AdamW control:** `runs/ratchet/tinybrain/final.pt`, used in a
  separate same-optimizer comparison with the transformer.
- Both models use the same ARC deterministic record split and packed-stream
  seeds.  Within each context/arm comparison, training and evaluation batches
  are identical.  Fine-tuning uses a fresh optimizer because extending the
  transformer position table changes its shape.
- Primary fine-tune: 2,000 steps, batch 8, at 512 and 1024 tokens.  The 2048
  probe uses 1,000 steps and batch 2 to fit the card.  The learning-rate
  schedule has 200 warmup steps followed by cosine decay to 10% of the base LR.
- Shared evaluation uses 128 batches: batch 2 at 512/1024 (130,816 and 261,888
  next-byte targets), and batch 1 at 2048 (262,016 targets).  NLL is next-byte
  cross-entropy in nats/target.

The extension-plus-short-fine-tune protocol is important: it is **not** a
from-scratch long-context training comparison.  The preserved checkpoints were
both trained at 256 tokens, and the primary Ratchet/transformer arms also use
their original optimizers (Muon versus AdamW).  The separate AdamW arm is the
closer optimizer control.

## Held-out quality

Values below are from `shared_eval_all.json` and `shared_eval_2048.json`, not
from the smaller 32-batch evaluation used during fine-tuning.

| Context | Comparison | Initial NLL (transformer / Ratchet) | Final NLL (transformer / Ratchet) | Mean paired gap, Ratchet − transformer | Ratchet batch wins |
|---:|---|---:|---:|---:|---:|
| 512 | Ratchet-Muon vs transformer-AdamW | 2.224553 / 1.911122 | **1.406203 / 1.205778** | **−0.200425** | 128/128 |
| 512 | Ratchet-AdamW vs transformer-AdamW | 2.224553 / 2.126231 | **1.406203 / 1.318002** | **−0.088201** | 126/128 |
| 1024 | Ratchet-Muon vs transformer-AdamW | 2.859481 / 2.608046 | **1.346589 / 1.149663** | **−0.196926** | 128/128 |
| 1024 | Ratchet-AdamW vs transformer-AdamW | 2.859481 / 2.743107 | **1.346589 / 1.280701** | **−0.065888** | 124/128 |
| 2048 | Ratchet-Muon vs transformer-AdamW | 3.125705 / 2.962939 | **1.510651 / 1.192570** | **−0.318081** | 128/128 |

Thus, **Ratchet still beat the baseline transformer in this extension and
fine-tune probe through 2048 tokens**.  The advantage was larger with Muon than
with the same-optimizer AdamW control.  It does not establish that a properly
trained from-scratch Ratchet will beat a properly trained long-context
transformer, or that Ratchet will reason or call tools better.

## End-to-end fine-tuning throughput

These rates include the real packed data stream and the training loop, but
exclude model loading and initial/final evaluation.  They are measured in
`finetune.json`, `adamw_finetune.json`, and `finetune-2048.json`.

| Context / batch | Transformer AdamW | Ratchet AdamW | Ratchet-Muon | Transformer / Ratchet-Muon |
|---|---:|---:|---:|---:|
| 512 / 8 | 374–378k tokens/s | 109.0k tokens/s | 83.6k tokens/s | **4.52×** |
| 1024 / 8 | 351–353k tokens/s | 105.5k tokens/s | 97.8k tokens/s | **3.59×** |
| 2048 / 2 | 223.9k tokens/s | not run | 32.2k tokens/s | **6.95×** |

The same-optimizer control is 3.43× and 3.34× faster for the transformer at
512 and 1024, respectively.  These are hardware- and implementation-specific
rates, not universal architecture constants.

## Controlled optimization benchmark

`throughput.json` contains repeated forward/backward/gradient-clipping/optimizer
steps on fixed random batches (no data loading or evaluation).  Values are
median target tokens/second over three repeats; batch is 8 except at 2048,
where it is 1.

| Context / batch | Transformer FP32 | Transformer BF16 | Ratchet chunk 64 AdamW | Ratchet chunk 128 AdamW | Ratchet-Muon chunk 64 |
|---|---:|---:|---:|---:|---:|
| 256 / 8 | 448k | 621k | 112k | 155k | 66k |
| 512 / 8 | 464k | 993k | 115k | 167k | 93k |
| 1024 / 8 | 390k | 1,237k | 112k | 165k | 102k |
| 2048 / 1 | 219k | 568k | 18k | 34k | not measured |

### What helped and what did not

- **Transformer BF16 autocast:** approximately 1.39×, 2.14×, 3.17×, and 2.59×
  at 256, 512, 1024, and 2048 (batch 1), respectively.  It is the clearest
  transformer optimization.  Loss values remained finite; a downstream quality
  check is still required before adopting it for a final run.
- **Ratchet BF16 autocast:** no consistent benefit (about 0.87×, 0.96×, and
  1.04× at 256, 512, and 1024).  The float32 Cholesky core dominates the cost.
- **Larger Ratchet chunks:** chunk 128 was about 1.39×, 1.46×, 1.48×, and 1.82×
  faster than chunk 64 at 256, 512, 1024, and 2048.  This is an optimization
  candidate, not a numerically neutral change.  `chunk_audit.json` shows that
  float32 predictions diverge as chunks grow; chunks above the adaptive
  decay-based limit can become unstable.  Keep chunk 64 for the conservative
  RL/SFT baseline until a larger-chunk numerical and quality audit passes.
- **`torch.compile`:** `compile.json` measured Ratchet chunk 64 at 202k and
  220k tokens/s at 256 and 512 (about 1.8–1.9× over eager), and Ratchet chunk
  128 at 232k tokens/s at 1024 (about 1.4×).  First compilation took about
  10–12 seconds; later repeats reused the cache.  Dynamo reported graph breaks,
  so this is an optional post-warmup optimization, not a default training
  setting.  Transformer compile did not beat BF16 autocast.
- Experimental precision-inverse and data-concatenation changes were tested
  but not retained because they did not show a consistent, useful gain.

For scale, the preserved 50k runs processed 102M target tokens in approximately
286 s (transformer), 1,650 s (Ratchet-Muon), and 7,848 s (Ratchet-BOCPD) on the
same GPU: about 357k, 62k, and 13k target tokens/s respectively.  Those older
numbers include their original evaluation/checkpoint protocol and should not
be mixed directly with the table above.

## Recommendation for SFT and RL

1. **Use the conventional transformer for the main SFT+RL line.**  Train a new
   model at the actual target context, preferably with RoPE (or train the
   position table at that length), and use BF16 autocast/AdamW.  It has the
   best measured throughput and a simpler, conventional rollout/RL integration
   path.  Neither preserved model currently has a full KV/core cache; implement
   and benchmark caching before RL rollouts.
2. **Keep Ratchet-Muon as an SFT-only quality branch.**  It remained ahead in
   this probe, but costs roughly 3.6–7× more training time in the measured
   settings.  Use the ordinary cross-entropy head, no BOCPD/Böhning output
   posterior, and conservative chunk 64 until further audits pass.  Optional
   compilation can be enabled after warmup.  Ratchet-AdamW is the simpler
   control when optimizer throughput matters more than the last NLL.
3. **Do not start RL with BOCPD or the persistent Böhning posterior.**  BOCPD
   was much slower in the preserved run and uses detached discrete regime
   updates.  Ratchet also still lacks the full-model KV/core cache and the
   RL-specific unified update described in `runs/ratchet/README.md`; the
   transformer's generation path likewise recomputes its context today.
4. Before a large commitment, run a matched SFT pilot on real reasoning and
   tool-call data at 2k/4k context and measure RL rollout throughput.  The
   current TinyBrain byte-NLL result is not evidence of downstream task quality.

## Reproduce

Set `WEIRDLMS_DATA` to the local TinyBrain JSONL if it is not at the preserved
path.  All GPU commands should be blocking calls through the unload helper;
see `~/Projects/basalt-unload/README.md`.

```bash
export PYTHONPATH=src

# Controlled throughput and optional compile probe
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/benchmark.py \
  --output runs/context-throughput/throughput.json --repeats 3
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/benchmark.py --compile-only \
  --output runs/context-throughput/compile.json --repeats 2

# Primary extension + fine-tune arms
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/finetune.py --seq-lens 512 1024 \
  --steps 2000 --eval-batches 32 --eval-batch-size 2 \
  --output-dir runs/context-throughput/checkpoints \
  --output runs/context-throughput/finetune.json

# Same-optimizer Ratchet-AdamW control
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/finetune_adamw.py

# 2048-token small-batch probe
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/finetune.py --seq-lens 2048 \
  --steps 1000 --batch-size 2 --eval-batches 32 --eval-batch-size 1 \
  --output-dir runs/context-throughput/checkpoints-2048 \
  --output runs/context-throughput/finetune-2048.json

# Shared evaluation and numerical chunk audit
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/evaluate_shared.py
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/evaluate_2048.py
~/Projects/basalt-unload/basalt-gpu .venv/bin/python \
  runs/context-throughput/chunk_audit.py
```

The `.pt` files are local gitignored checkpoints.  JSON metrics and these
scripts are the versioned reproduction artifacts.
