# `tinybrain-update-ft`

Candidate late fine-tune of the canonical ARC-LM checkpoint, produced during the
batch-update audit. It is **not** a replacement for the canonical checkpoint
until seeded replication, a fresh held-out evaluation, and SFT/generation checks
are complete.

- Source: `runs/arc-lm/tinybrain-pretrained/latest.pt` (step 50,000).
- Additional training: **3,000 steps**, batch 8, sequence length 256.
- Total: **53,000 steps**, **108,120,000 target tokens**.
- Update settings: β=0.2, two-sided, Adam LR 0.00005, `trust=0.01`,
  `w_trust=0.0001`; rich poles and output bias inherited from the source.
- Full fixed 256-batch evaluation (261,120 target tokens): mean NLL
  **1.654199**, upper batch median **1.614563**, first-64 NLL **1.579671**.
- Canonical 50,000-step reference on the same evaluator: mean NLL **1.657820**,
  first-64 NLL **1.583546**.
- A zero-additional-step resume preserved every model tensor exactly (maximum
  difference 0), preserved optimizer step 53,000, and inherited β=0.2, 32 free
  sweeps, 16 nudge sweeps, and two-sided mode when flags were omitted.
- A 32-token greedy smoke generation remains repetitive (see `generation.txt`);
  this is not a coherent-generation or SFT validation result.
- Model and optimizer tensors are finite. `final.pt` and `latest.pt` have the
  same SHA-256:
  `5f1d5310d3a7650db5e3eed36c00bdfc97f0c62172cb0ca0f64202e15f3b905e`.

See `evaluation.json`, `metrics.jsonl`, `summary.json`, and
[the update-audit report](../docs/UPDATE_AUDIT.md) for the matched ablations and
limitations. Checkpoints are local ignored artifacts; text results are versioned.
