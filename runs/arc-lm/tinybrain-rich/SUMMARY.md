# `tinybrain-rich`

Migrated from ARC-LM `outputs/tinybrain-rich`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **20,000 steps**, **20,400,000 target tokens**, batch 4, sequence length 256, adam.

**Result:** final logged validation NLL **1.894513**. Rich-pole batch-4 run through step 20,000; later fine-tuned in `tinybrain-rich-ft`.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
