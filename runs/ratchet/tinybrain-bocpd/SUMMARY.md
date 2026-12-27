# Ratchet-LM TinyBrain — BOCPD regime mixture

Implemented optional chunked BOCPD over fresh-prior run-length conjugate cores
and pretrained it on the same TinyBrain stream as the preserved Ratchet runs.

- **Model:** 2,461,256 parameters; width 192, four layers, four heads, core
  width 48, one residual bank, and attention every second layer.  The BOCPD
  option adds no learned parameters.
- **BOCPD:** R=2 run-length hypotheses, transition chunks of 8 tokens, hazard
  0.05 per chunk, Gaussian observation variance 0.1, detached posterior
  updates.  Larger chunks are a parallel-scan approximation; chunk size 1 is
  the exact token-level recurrence.
- **Training:** 50,000 steps, batch 8, sequence 256, **102M target tokens**;
  the same Muon/AdamW schedules as `tinybrain-muon`; **7,848.42 seconds**
  (about 130m48s) on the RTX 5070 Ti.
- **Fixed 16-batch validation:** NLL **1.242349** at step 50,000 (also the best
  checkpoint), down from 5.540944.  The preserved Muon run scored 1.247322.
- **Shared 256-batch ARC holdout (261,120 targets):**

  | Model | NLL | Bits/byte | Perplexity |
  |---|---:|---:|---:|
  | **Ratchet + BOCPD, final 50k** | **1.210308** | **1.746105** | **3.354517** |
  | Ratchet + Muon, final 50k | 1.221776 | 1.762650 | 3.393208 |
  | Ratchet + AdamW, final 50k | 1.306702 | 1.885173 | 3.693972 |
  | Transformer, final 50k | 1.411875 | 2.036906 | 4.103644 |

  BOCPD improved on Muon by **0.011468 nats/target** and won **191/256**
  paired batches; it improved on AdamW by 0.096395 and on the transformer by
  0.201568 nats/target.  All evaluated parameters were finite.
- **Verification:** literal-stream BOCPD reference tests, causality and
  finite-gradient tests (including non-detached weights), checkpoint/resume
  tests, and the full test suite pass.  The BOCPD scan agrees with the
  float64 literal reference to approximately `3e-9` in the tests.

The improvement is not uniform over the training curve: BOCPD was slightly
worse than Muon at several early/mid checkpoints and was better at 40k–50k.
This is one seed and a chunked-BOCPD experiment, not evidence of streaming or
long-context superiority.  This BOCPD run uses the ordinary cross-entropy
output head; the separate opt-in full Böhning posterior and its 50k run are
documented in [`../tinybrain-bohning/SUMMARY.md`](../tinybrain-bohning/SUMMARY.md).
The RL-specific unified update and cached full-model streaming inference remain
unimplemented.

Checkpoints are gitignored local artifacts.  See `../README.md`,
`../docs/FINDINGS.md`, and `screen_results.json` for reproduction commands,
screens, protocol, and limitations.
