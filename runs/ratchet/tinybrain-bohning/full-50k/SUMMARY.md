# Ratchet-LM TinyBrain — Böhning persistent posterior, final 50k

## Protocol

The run used the same local `exnivo/tinybrain-base` blob, ARC deterministic split (seed 1337), UTF-8 byte vocabulary, and packed stream as the preserved Ratchet runs.  The model had **2,461,256 parameters**: width 192, four layers/heads, FFN width 768, core feature/value width 48, 64-token core chunks, one residual bank with decay floor 0.95, and attention every second layer.

Training used batch 8, sequence length 256, **50,000 steps / 102,000,000 target tokens**, and 2,000 warmup steps followed by cosine decay.  The output posterior was persistent and updated once after each training batch's logits were computed:

- prior precision **1**, Böhning curvature **0.5**, decay **0.995 per training batch**;
- whole-batch sufficient-statistic update (`bohning_update_chunk_size=None`);
- Muon matrix LR **0.005**, minimum **0.0005**, momentum **0.95**, five Newton–Schulz steps, Nesterov updates, zero Muon weight decay;
- auxiliary AdamW LR **0.003**, minimum **0.0003**, weight decay **0.1**;
- gradient clipping **1.0**, fixed 16-batch validation every 1,000 steps.

**No BOCPD was enabled.**  The training loop took **1,850.45 seconds** (about 30m50s) on the RTX 5070 Ti.  The exact command is in [`../../README.md`](../../README.md).

## Results

The fixed 16-batch validation curve was:

| Step | Target tokens | Böhning NLL | Muon NLL | BOCPD NLL |
|---:|---:|---:|---:|---:|
| 0 | 0 | 5.549076 | 5.570722 | 5.540944 |
| 1,000 | 2,040,000 | 2.248556 | 2.150973 | 2.008839 |
| 5,000 | 10,200,000 | 1.675423 | 1.646467 | 1.665128 |
| 10,000 | 20,400,000 | 1.542109 | 1.510074 | 1.528470 |
| 20,000 | 40,800,000 | 1.375808 | 1.377532 | 1.382062 |
| 30,000 | 61,200,000 | 1.315303 | 1.310859 | 1.311174 |
| 40,000 | 81,600,000 | 1.272572 | 1.270561 | 1.267699 |
| 47,000 | 95,940,000 | **1.250180** | 1.247941 | 1.245994 |
| 50,000 | 102,000,000 | 1.252561 | **1.247322** | **1.242349** |

The best fixed-validation checkpoint was step 47,000, but the final checkpoint was better on the larger shared holdout and is therefore the reported model.  The step-47,000 checkpoint scored **1.227285** on that holdout ([supplementary evaluation](../shared_evaluation_best.json)).

On the identical **256-batch / 261,120-target ARC holdout**:

| Model | Parameters | NLL | Bits/byte | Perplexity |
|---|---:|---:|---:|---:|
| Ratchet + BOCPD, final 50k | 2,461,256 | **1.210308** | **1.746105** | **3.354517** |
| Ratchet + Muon, final 50k | 2,461,256 | 1.221776 | 1.762650 | 3.393208 |
| **Ratchet + Böhning, final 50k** | **2,461,256** | **1.225241** | **1.767649** | **3.404986** |
| Ratchet + AdamW, final 50k | 2,461,256 | 1.306702 | 1.885173 | 3.693972 |
| Transformer + AdamW, final 50k | 1,927,680 | 1.411875 | 2.036906 | 4.103644 |

Böhning was **0.003465 nats/target worse than Muon** (worse in 152/256 paired batches) and **0.014933 worse than BOCPD** (worse in 205/256), but **0.081461 better than AdamW Ratchet** and **0.186634 better than the transformer** (better in 256/256 paired batches).  All evaluated parameters were finite.  Machine-readable results are in [`../shared_evaluation.json`](../shared_evaluation.json).

The final 64-byte generation sample for prompt `The mechanism is` was:

```text
 an individual substance between the body and a series of mechan
```

This is a byte-level sample, not evidence of reliable prose or downstream instruction-following quality.

## Scope and limitations

The posterior is full over the identifiable, centered output-weight subspace: it uses a full shared feature precision, not a diagonal or low-rank approximation.  The class-mean logit direction is unidentifiable and is projected out.  Persistent mode is the useful global-learning variant; per-sequence reset mode was retained as an ablation.  The selected whole-batch update evaluates pseudo-targets at the incoming posterior and then accumulates the batch's sufficient statistics, so it is a linearized batch update rather than an exact token-by-token posterior recurrence.  `bohning_update_chunk_size` provides a slower sequential-chunk alternative; chunk size 1 in the causal kernel is exact, while larger chunks use fixed-point approximations.

This is one seed and one tuned schedule.  The auxiliary AdamW LR differs from the preserved Muon run (0.003 versus 0.001), selected by the 5k screens, so this is not a controlled one-variable architecture ablation.  No posterior-predictive variance correction was added after the uncertainty screens; generation/evaluation does not update the posterior on holdout data.  Cached full-model streaming inference and the RL-specific unified update remain outside this experiment.

See [`../screen_results.json`](../screen_results.json) for all 31 screen records and the legacy-divergence note.  Checkpoints are gitignored local artifacts.
