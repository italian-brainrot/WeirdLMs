# `tinybrain-batch8-ft`

Migrated from ARC-LM `outputs/tinybrain-batch8-ft`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **50,000 steps**, **102,000,000 target tokens**, batch 8, sequence length 256, adam.

**Result:** final logged validation NLL **1.687857**. Batch-8 fine-tune segment through step 50,000; its verified final state became `tinybrain-pretrained`.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
