# `tinybrain_aggressive`

Ablation of the original more aggressive BTLM regime: **1,000 steps**,
**1,020,000 target tokens**, depth 4, two trees/update, `eta=.03`, and leaf cap
`.2`. The same data stream and count base as the stable run were used.

**Result:** validation deteriorated after the early pilot; the 64-batch final
NLL is **3.496468** (**5.044337 bits/byte**), versus 2.188344 for the stable
run. The count base alone is 2.296470. Retained to document why the stable
shrinkage settings were necessary; see `../docs/FINDINGS.md`.
