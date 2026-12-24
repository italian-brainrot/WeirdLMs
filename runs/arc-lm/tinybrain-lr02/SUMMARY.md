# `tinybrain-lr02`

Migrated from ARC-LM `outputs/tinybrain-lr02`.

ARC-LM: **1,377,536 parameters**, width 256, 4 attractor layers, default 6-pole basis. Logged training: **20,000 steps**, **20,400,000 target tokens**, batch 4, sequence length 256, sgd.

**Result:** final logged validation NLL **1.775190**. Historical 20,000-step default-pole SGD baseline; superseded by `tinybrain-pretrained`.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
