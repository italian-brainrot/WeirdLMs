# Transformer TinyBrain baseline

A conventional pre-norm decoder-only byte transformer was trained from scratch
on `exnivo/tinybrain-base`.

- **Model:** 1,927,680 parameters; width 192, 4 layers, 4 heads, FFN width 768,
  sequence length 256, no dropout.
- **Training:** 50,000 steps, batch 8, **102,000,000 target tokens**, AdamW with
  warmup and cosine decay; 285.8 seconds on the RTX 5070 Ti.
- **Training-log validation:** NLL **1.433757** on 16 fixed batches (best at the
  final step), down from 5.570811 initially.
- **Shared held-out evaluation:** NLL **1.432798** (2.067090 bits/byte) on 256
  batches / 261,120 target tokens from 254 records.
- **Same-evaluation references:** ARC-LM canonical **1.678182**, ARC-LM
  update-fidelity candidate **1.673585**, BTLM **2.360815**.

The shared set excludes two records that BTLM read during training but ARC-LM
and the transformer held out. See [the comparison findings](../docs/FINDINGS.md)
and `comparison.json` for the protocol and exact metrics. DeltaLM is not ranked
here because its checkpoints use a 30,522-token BERT vocabulary and a different
prepared data slice.

Checkpoints are local gitignored artifacts. Text metrics, configuration,
`summary.json`, `evaluation.json`, and `comparison.json` are versioned.
