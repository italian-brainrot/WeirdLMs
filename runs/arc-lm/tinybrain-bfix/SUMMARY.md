# `tinybrain-bfix`

Migrated from ARC-LM `outputs/tinybrain-bfix`.

ARC-LM: **1,377,536 parameters**, width 256, 4 attractor layers, default 6-pole basis. Logged training: **2,000 steps**, **2,040,000 target tokens**, batch 4, sequence length 256, sgd.

**Result:** final logged validation NLL **2.196026**. Bug-fix probe for skip-drive indexing and related update fixes.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
