# WeirdLMs

A project for experiments with unusual language-model architectures and learning rules.

## Status

The repository now includes a reusable BTLM implementation, TinyBrain data pipeline, resumable trainer, evaluator, and tests. The migrated ARC-LM and DeltaLM artifacts remain available below.

## BTLM quickstart

```bash
python -m pip install -e .
python -m weird_lms.btlm_train --output-dir runs/btlm/tinybrain --steps 1000 --device cuda
python -m weird_lms.btlm_eval runs/btlm/tinybrain/final.pt --eval-batches 64 --device cuda
```

The default data source is the local `exnivo/tinybrain-base` Hugging Face cache; pass `--data` for another local JSONL. See [`runs/btlm/README.md`](runs/btlm/README.md) for the stable hyperparameters, GPU-unload helper usage, resume rules, and measured limitations.

## Layout

- `runs/btlm/` — reusable BTLM design notes, stable TinyBrain run, and aggressive regularization ablation.
- `runs/arc-lm/` — 17 migrated ARC-LM TinyBrain runs, plus the original design and training documentation.
- `runs/deltalm/` — the migrated DeltaLM TinyBrain small and proper experiments, plus the original design and findings documentation.
- `runs/` also holds run-specific scripts and configs alongside their artifacts.
- `data/` — shared large datasets and caches.
- `src/weird_lms/` — reusable BTLM model, TinyBrain data pipeline, trainer, and evaluator.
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

Checkpoints, prepared NumPy arrays, and caches are gitignored. Text configs, metrics, summaries, findings, and `SUMMARY.md` files are intended to be versioned. Run-specific prepared data remains beside the relevant experiment rather than in the shared `data/` directory.
