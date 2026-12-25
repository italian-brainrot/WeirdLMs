# ARC-LM update-fidelity investigation

This run contains the batch-level autograd audit and matched TinyBrain probes
behind [the update-audit report](../docs/UPDATE_AUDIT.md). The canonical
50,000-step checkpoint remains the default; `tinybrain-update-ft/` is a separate
candidate, not a silently promoted replacement.

Key results:

- On one canonical real batch, reducing β from 0.2 to 0.05 lowers contrastive
  update relative L2 error from **0.00120893** to **0.00008432**, while readout
  error stays near `3e-7`.
- Fresh 3,000-step full-eval NLL is **1.961341** at β=0.2 versus **1.964333** at
  β=0.05; the 1,000-step fine-tune is effectively tied. Thus better gradient
  fidelity does not justify changing the default β.
- The canonical next Adam step for `W` is about **9.74×** its `w_trust=.0005`
  cap, so optimizer caps matter as much as the local gradient audit.
- A 3,000-step late fine-tune with `w_trust=.0001` reaches full-eval mean NLL
  **1.654199**, versus **1.654414** at `.0005` and **1.657820** for the
  unextended canonical checkpoint. The small between-cap difference needs
  seeded replication before adoption.

Artifacts:

- `audit_canonical_beta02.json`, `audit_canonical_beta005.json`: exact per-tensor
  comparisons for the same real batch.
- `audit_grid.json`: β, free-sweep, nudge-sweep, and one-sided sweep results.
- `evaluation.json`: consistent 256-batch evaluations for all reported probes.
- `metrics_*.jsonl`: training/validation logs for the fresh and fine-tune runs.

All probe checkpoints other than the canonical and retained candidate are local
temporary artifacts and are not committed. See the report for commands, metric
definitions, and remaining limitations.
