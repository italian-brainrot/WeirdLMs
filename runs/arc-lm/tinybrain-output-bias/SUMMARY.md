# `tinybrain-output-bias`

Migrated from ARC-LM `outputs/tinybrain-output-bias`.

ARC-LM: **1,377,793 parameters**, width 256, 4 attractor layers, default 6-pole basis, output bias. Logged training: **1,000 steps**, **1,020,000 target tokens**, batch 4, sequence length 256, sgd.

**Result:** final logged validation NLL **2.340269**. Probe of a learned output bias without prior initialization.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
