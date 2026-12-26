# Ratchet-LM findings

## Preserved TinyBrain run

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
evaluated both checkpoints on **256 batches × 4 sequences × 255 targets =
261,120 targets**.  Both models were evaluated with the same next-token
alignment and byte vocabulary.

| Model | Parameters | NLL | Bits/byte | Perplexity |
|---|---:|---:|---:|---:|
| **Ratchet-LM, final 50k** | 2,461,256 | **1.306702** | **1.885173** | **3.693972** |
| Transformer, 50k | 1,927,680 | 1.411875 | 2.036906 | 4.103644 |
| Ratchet-LM, best-fixed-val 47k | 2,461,256 | 1.310653 | 1.890872 | 3.708594 |

Ratchet's final NLL was **0.105173 nats/target lower** than the transformer on
this exact stream.  All evaluated parameters were finite.  The transformer was
re-evaluated here rather than quoting its older 254-record number (1.432798),
because this utility intentionally uses all 256 ARC-held-out records and does
not perform the BTLM overlap exclusion.  Thus the table is a valid direct
Ratchet/transformer comparison, but it is not a claim about the older BTLM
comparison protocol.

The final 64-byte generation sample for prompt `The mechanism is` was:

```text
 an inequality of regular integration, researching waves of bloo
```

This is a byte-level sample, not evidence of reliable prose or downstream
instruction-following quality.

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

This is one seed and one small byte-level corpus/run.  It does not establish
streaming/continual-learning superiority, long-context associative recall,
or scaling laws.  The implementation does not yet include the proposal's full
Böhning output-head posterior, BOCPD regime mixture, Muon optimizer, RL update,
or cached full-model streaming inference.  Those remain separate experiments,
not hidden assumptions behind the reported NLL.
