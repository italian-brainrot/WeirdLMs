# `tinybrain-rich-ft`

Migrated from ARC-LM `outputs/tinybrain-rich-ft`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **50,000 steps**, **51,000,000 target tokens**, batch 4, sequence length 256, adam.

**Result:** final logged validation NLL **1.750724**. Rich-pole batch-4 fine-tune segment through step 50,000.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
