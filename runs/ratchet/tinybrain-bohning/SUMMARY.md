# Ratchet-LM TinyBrain — full Böhning output posterior

Implemented an opt-in, centered multinomial Böhning output posterior with a full shared `d_model × d_model` feature precision and vocabulary natural means.  The ordinary cross-entropy head remains the default; BOCPD was **not** used for this experiment.

- **Full run:** `full-50k/`, 50,000 steps / 102M targets, persistent whole-batch posterior updates, decay 0.995 per training batch, prior precision 1, curvature 0.5, Muon LR 0.005/minimum 0.0005, auxiliary AdamW LR 0.003/minimum 0.0003.  Training took **1,850.45 seconds** on the RTX 5070 Ti.
- **Fixed 16-batch validation:** final NLL **1.252561**; best fixed-validation checkpoint was step 47,000 at **1.250180**.
- **Shared 256-batch ARC holdout (261,120 targets):**

  | Model | NLL | Bits/byte | Perplexity |
  |---|---:|---:|---:|
  | Ratchet + BOCPD, final 50k | **1.210308** | **1.746105** | **3.354517** |
  | Ratchet + Muon, final 50k | 1.221776 | 1.762650 | 3.393208 |
  | **Ratchet + Böhning, final 50k** | **1.225241** | **1.767649** | **3.404986** |
  | Ratchet + AdamW, final 50k | 1.306702 | 1.885173 | 3.693972 |
  | Transformer + AdamW, final 50k | 1.411875 | 2.036906 | 4.103644 |

  Böhning was **0.003465 nats/target worse than Muon** and **0.014933 worse than BOCPD**, but **0.081461 better than AdamW Ratchet** and **0.186634 better than the transformer** on the identical stream.  The step-47,000 checkpoint scored 1.227285 on this holdout ([best-checkpoint evaluation](shared_evaluation_best.json)), so the final checkpoint was retained.
- **Mode result:** persistent global posterior updates were useful; per-sequence reset ablations remained poor (best 1k NLL 4.178043).  Larger chunk sizes are causal fixed-point approximations, not exact token-level updates; chunk size 1 is exact.  The selected whole-batch persistent update is a linearized batch update, not a claim of exact sequential token-level inference.
- **Verification:** 65 tests pass, including literal Gaussian references, causal/chunk-size-one checks, finite gradients, batch/sequential updates, and persistent checkpoint/resume equivalence.  All evaluated parameters were finite.

See [`full-50k/SUMMARY.md`](full-50k/SUMMARY.md) for the complete protocol and generation, [`screen_results.json`](screen_results.json) for all screens, and [`../docs/FINDINGS.md`](../docs/FINDINGS.md) for the comparison and limitations.  Checkpoints are gitignored local artifacts.
