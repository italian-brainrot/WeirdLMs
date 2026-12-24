# WeirdLMs

A project for experiments with unusual language-model architectures and learning rules.

## Status

This is the project skeleton and run-migration stage. Reusable data preparation, training, evaluation, generation, and checkpointing code has not been merged yet; the original implementation remains in the ARC-LM and DeltaLM checkouts.

## Layout

- `runs/arc-lm/` — 17 migrated ARC-LM TinyBrain runs, plus the original design and training documentation.
- `runs/deltalm/` — the migrated DeltaLM TinyBrain small and proper experiments, plus the original design and findings documentation.
- `runs/` also holds run-specific scripts and configs alongside their artifacts.
- `data/` — shared large datasets and caches.
- `src/weird_lms/` — skeleton for future reusable library code and shared scripts.
- `tests/` — tests.

Every actual run directory has a short `SUMMARY.md`. See [the run index](runs/README.md) for a quick overview.

## Migrated and excluded runs

Migrated:

- All ARC-LM `outputs/` runs.
- DeltaLM `runs/tinybrain_small/`, including its GPU run and CPU benchmark.
- DeltaLM `runs/tinybrain_proper/`, including both the stabilized and diverged runs and their prepared data.

Excluded: DeltaLM `runs/base_tinybrain/`, including `long_24k`, is the conventional transformer training that was not part of the unusual-model project. It remains untouched in the DeltaLM checkout.

## Source-path compatibility

The artifacts now live in WeirdLMs. Local-only symlinks preserve the original paths used by the source checkouts:

- `ARC-LM/outputs` → `WeirdLMs/runs/arc-lm`
- `DeltaLM/runs/tinybrain_small` → `WeirdLMs/runs/deltalm/tinybrain_small`
- `DeltaLM/runs/tinybrain_proper` → `WeirdLMs/runs/deltalm/tinybrain_proper`

These symlinks are not versioned. They also keep the excluded baseline's existing path to the shared `tinybrain_proper/data` directory working. Inside the migrated DeltaLM experiments, relative aliases named `run` and `run_diverged` likewise preserve the original leaf paths while the actual directories use descriptive names (`gpu_200`, `stable_23318`, and `diverged_24086`).

## Artifact storage

Checkpoints, prepared NumPy arrays, training logs, and caches are gitignored. Text configs, metrics, summaries, findings, and `SUMMARY.md` files are intended to be versioned. Run-specific prepared data remains beside the relevant experiment rather than in the shared `data/` directory.
