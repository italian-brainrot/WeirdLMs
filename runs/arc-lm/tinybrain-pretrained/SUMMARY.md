# `tinybrain-pretrained`

Migrated from ARC-LM `outputs/tinybrain-pretrained`.

ARC-LM: **1,902,081 parameters**, width 256, 4 attractor layers, rich 10-pole basis, output bias. Logged training: **50,000 steps**, **102,000,000 target tokens**, batch 8, sequence length 256, adam.

**Result:** final logged validation NLL **1.687857**; full 256-batch evaluation NLL **1.657820** (first-64 comparison NLL **1.583546**). Canonical 50,000-step batch-8 rich-pole checkpoint.

Checkpoints, `metrics.jsonl`, and `summary.json` are in this directory. See [findings](../docs/FINDINGS.md) and the [training guide](../docs/TRAINING.md).
