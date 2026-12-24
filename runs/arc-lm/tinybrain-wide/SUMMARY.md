# `tinybrain-wide`

Migrated from ARC-LM `outputs/tinybrain-wide`.

ARC-LM: **4,180,097 parameters**, width 384, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **5,000 steps**, **5,100,000 target tokens**, batch 4, sequence length 256, adam.

**Result:** final logged validation NLL **2.040844**. Width-384 probe; not adopted because the small gain did not justify the compute.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
