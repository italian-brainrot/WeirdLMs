# Ratchet-LM TinyBrain — Muon

Implemented single-device hybrid Muon/AdamW optimization and pretrained the
same 2,461,256-parameter Ratchet-LM architecture used by the AdamW baseline.

- **Training:** 50,000 steps, batch 8, sequence 256, **102M target tokens**;
  Muon matrix LR 0.005/minimum 0.0005, auxiliary AdamW LR 0.001/minimum 0.0001,
  five Newton–Schulz steps, zero Muon matrix weight decay; 1,649.01 seconds on
  RTX 5070 Ti.
- **Fixed 16-batch validation:** NLL **1.247322** at step 50,000 (also the best
  checkpoint), down from 5.570722.
- **Shared 256-batch ARC holdout (261,120 targets):** NLL **1.221776**
  (1.762650 bits/byte), versus **1.306702** for the AdamW Ratchet and
  **1.411875** for the transformer on the identical stream.  Muon improved on
  AdamW by **0.084927 nats/target** and won 254/256 paired batches.
- **Validation:** optimizer numerical/state tests, trainer resume tests, and
  shared-stream evaluation tests pass; all evaluated parameters were finite.

Checkpoints are gitignored local artifacts.  See `../README.md` and
`../docs/FINDINGS.md` for reproduction commands, optimizer screens, protocol,
and limitations.
