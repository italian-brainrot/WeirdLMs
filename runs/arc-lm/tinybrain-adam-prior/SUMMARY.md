# `tinybrain-adam-prior`

Migrated from ARC-LM `outputs/tinybrain-adam-prior`.

ARC-LM: **1,377,793 parameters**, width 256, 4 attractor layers, default 6-pole basis, output bias. Logged training: **20,000 steps**, **20,400,000 target tokens**, batch 4, sequence length 256, adam.

**Result:** final logged validation NLL **1.902893**. Adam with an output-bias prior; a 20,000-step comparison run.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
