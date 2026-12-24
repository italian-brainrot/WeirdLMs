# `tinybrain`

BTLM byte-level pretraining on `exnivo/tinybrain-base`: **1,000 steps**, batch 4,
sequence length 256, **1,020,000 target tokens**, and **2,000 trees**. The stable
configuration uses `eta=.003`, depth 4, two trees/update, and capped leaves.

**Result:** 64-batch held-out NLL **2.188344** (**3.157113 bits/byte**) on 32,640
target tokens; count-base-only NLL is 2.296470. The training log's eight-batch
final NLL is 2.086157. Checkpoints are `final.pt` and resumable `latest.pt`;
see `evaluation.json`, `metrics.jsonl`, and `../docs/FINDINGS.md`.

Generation remains mostly gibberish (`generation.txt`); this is a research
result, not a claim of fluent LLM quality.
