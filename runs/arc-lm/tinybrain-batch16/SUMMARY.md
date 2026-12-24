# `tinybrain-batch16`

Migrated from ARC-LM `outputs/tinybrain-batch16`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **750 steps**, **3,060,000 target tokens**, batch 16, sequence length 256, adam.

**Result:** final logged validation NLL **2.109936**. Batch-size probe; batch 16 was not adopted.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
