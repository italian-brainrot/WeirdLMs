# Run index

Every actual run directory has a short `SUMMARY.md`. DeltaLM experiment directories also have an overview summary because each contains two related runs.

Metrics below are reproduced as logged; evaluation batches differ, so values from different protocols should not be ranked directly. The transformer and Ratchet runs include separate shared held-out comparisons; see [the transformer findings](transformer/docs/FINDINGS.md) and [the Ratchet findings](ratchet/docs/FINDINGS.md).

## Long-context and throughput screen

[`context-throughput`](context-throughput/) extends the preserved checkpoints to
512/1024/2048 tokens and measures matched fine-tuning quality and training
throughput.  Ratchet-Muon remained ahead in this small probe, but the
transformer was substantially faster; BF16, chunk size, and compilation were
also screened.  See its [summary](context-throughput/SUMMARY.md) and
[protocol](context-throughput/README.md) before using the numbers for model
selection.

## Transformer baseline

| Run | Logged steps | Shared 254-record validation NLL |
|---|---:|---:|
| [`tinybrain`](transformer/tinybrain/) | 50,000 | **1.432798** |

The same evaluation gives ARC-LM canonical **1.678182**, ARC-LM update-fidelity candidate **1.673585**, and BTLM **2.360815**. The transformer and canonical ARC-LM runs both processed 102M target tokens and have nearly matched parameter counts. See [the comparison protocol](transformer/docs/FINDINGS.md).

## Ratchet-LM

| Run | Logged steps | Key validation result |
|---|---:|---:|
| [`tinybrain`](ratchet/tinybrain/) | 50,000 | AdamW; fixed 16-batch NLL **1.332787**; shared 256-batch ARC holdout **1.306702** |
| [`tinybrain-muon`](ratchet/tinybrain-muon/) | 50,000 | Hybrid Muon/AdamW; fixed 16-batch NLL **1.247322**; shared 256-batch ARC holdout **1.221776** |
| [`tinybrain-bocpd`](ratchet/tinybrain-bocpd/) | 50,000 | Two-regime chunked BOCPD + Muon/AdamW; fixed 16-batch NLL **1.242349**; shared 256-batch ARC holdout **1.210308** |
| [`tinybrain-bohning`](ratchet/tinybrain-bohning/) | 50,000 | Full centered multinomial Böhning output posterior + Muon/AdamW; fixed 16-batch NLL **1.252561**; shared 256-batch ARC holdout **1.225241** |

The Ratchet runs use exact gated RLS/Cholesky cores in a hybrid transformer
trunk; the BOCPD run adds fresh-prior run-length mixtures with predictive-
likelihood updates, and the Böhning run adds an opt-in full centered multinomial
output posterior. On the same 256-batch/261,120-target stream, the transformer
baseline scored **1.411875** NLL. Muon improves on AdamW Ratchet by
**0.084927 nats/target**, BOCPD improves on Muon by **0.011468**, and the Böhning
run scored **0.003465 nats/target worse than Muon** while beating AdamW Ratchet
by **0.081461**. See [`ratchet/docs/FINDINGS.md`](ratchet/docs/FINDINGS.md) for
the protocol, screening ablations, numerical audits, and limitations.

## BTLM

| Run | Logged steps | Key validation result |
|---|---:|---:|
| [`tinybrain`](btlm/tinybrain/) | 1,000 | 64-batch NLL **2.188344** (3.157113 bits/byte) |
| [`tinybrain-aggressive`](btlm/tinybrain_aggressive/) | 1,000 | 64-batch NLL **3.496468**; retained as a regularization ablation |

BTLM uses a count-based n-gram base plus boosted multi-output trees and trains
without backpropagation. See [`btlm/README.md`](btlm/README.md) for reproduction
commands and [`btlm/docs/FINDINGS.md`](btlm/docs/FINDINGS.md) for the ablation.

## ARC-LM

| Run | Logged steps | Key validation result |
|---|---:|---:|
| [`tinybrain`](arc-lm/tinybrain/) | 1,000 | 2.489645 |
| [`tinybrain-adam-prior`](arc-lm/tinybrain-adam-prior/) | 20,000 | 1.902893 |
| [`tinybrain-baseline100`](arc-lm/tinybrain-baseline100/) | 100 | 4.809046 |
| [`tinybrain-batch16`](arc-lm/tinybrain-batch16/) | 750 | 2.109936 |
| [`tinybrain-batch8`](arc-lm/tinybrain-batch8/) | 25,000 | 1.741191 |
| [`tinybrain-batch8-ft`](arc-lm/tinybrain-batch8-ft/) | 50,000 | 1.687857 |
| [`tinybrain-bfix`](arc-lm/tinybrain-bfix/) | 2,000 | 2.196026 |
| [`tinybrain-driveall`](arc-lm/tinybrain-driveall/) | 3,000 | 2.116636 |
| [`tinybrain-lr02`](arc-lm/tinybrain-lr02/) | 20,000 | 1.775190 |
| [`tinybrain-lr02-step1000`](arc-lm/tinybrain-lr02-step1000/) | 1,000 | 2.349498 |
| [`tinybrain-lr02-step10000`](arc-lm/tinybrain-lr02-step10000/) | 10,000 | 1.864021 |
| [`tinybrain-output-bias`](arc-lm/tinybrain-output-bias/) | 1,000 | 2.340269 |
| [`tinybrain-pretrained`](arc-lm/tinybrain-pretrained/) | 50,000 | 1.657820 full eval; 1.583546 first-64 |
| [`tinybrain-update-ft`](arc-lm/tinybrain-update-ft/) | 53,000 | candidate: 1.654199 full eval; 1.579671 first-64 |
| [`update-fidelity`](arc-lm/update-fidelity/) | audit + matched probes | batch gradient diagnostics and update ablations |
| [`tinybrain-prior`](arc-lm/tinybrain-prior/) | 1,000 | 2.295002 |
| [`tinybrain-rich`](arc-lm/tinybrain-rich/) | 20,000 | 1.894513 |
| [`tinybrain-rich-ft`](arc-lm/tinybrain-rich-ft/) | 50,000 | 1.750724 |
| [`tinybrain-wide`](arc-lm/tinybrain-wide/) | 5,000 | 2.040844 |

## DeltaLM

| Experiment | Runs | Key validation result |
|---|---|---|
| [`tinybrain_small`](deltalm/tinybrain_small/) | 200-step GPU + 200-step CPU benchmark | GPU **9.484760**; CPU **9.484797** |
| [`tinybrain_proper`](deltalm/tinybrain_proper/) | 23,318-step stabilized + 24,086-step diverged | Best **6.050504**; diverged final **59.311873** |

The historical conventional DeltaLM `base_tinybrain` runs were not migrated and are not listed here. The new self-contained transformer baseline is under [`transformer/`](transformer/).
