# `tinybrain-batch8`

Migrated from ARC-LM `outputs/tinybrain-batch8`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **25,000 steps**, **51,000,000 target tokens**, batch 8, sequence length 256, adam.

**Result:** final logged validation NLL **1.741191**. Fresh batch-8 schedule through step 25,000; later fine-tuned in `tinybrain-batch8-ft` and `tinybrain-pretrained`.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
