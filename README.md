# WeirdLMs

A project for experiments with unusual language-model architectures and learning rules.

## Status

The repository includes reusable BTLM, ARC-LM, Ratchet-LM, and conventional transformer implementations, TinyBrain data pipelines, resumable trainers, evaluators, update audits, shared-model comparisons, and tests. The migrated DeltaLM artifacts remain available below.

## BTLM quickstart

```bash
python -m pip install -e .
python -m weird_lms.btlm_train --output-dir runs/btlm/tinybrain --steps 1000 --device cuda
python -m weird_lms.btlm_eval runs/btlm/tinybrain/final.pt --eval-batches 64 --device cuda
```

The default data source is the local `exnivo/tinybrain-base` Hugging Face cache; pass `--data` for another local JSONL. See [`runs/btlm/README.md`](runs/btlm/README.md) for the stable hyperparameters, GPU-unload helper usage, resume rules, and measured limitations.

## Transformer baseline

A conventional decoder-only transformer baseline is trained with the same
TinyBrain byte vocabulary, ARC record split, and packed stream as the canonical
ARC-LM run:

```bash
PYTHONPATH=src python -m weird_lms.transformer_train \
  --output-dir runs/transformer/tinybrain --steps 50000 \
  --batch-size 8 --seq-len 256 --device cuda
```

The preserved 50,000-step run processed 102M target tokens. On a shared
254-record held-out evaluation, its NLL was **1.432798**, versus **1.678182**
for canonical ARC-LM and **2.360815** for BTLM. See
[`runs/transformer/docs/FINDINGS.md`](runs/transformer/docs/FINDINGS.md) for the
comparison protocol, the ARC-LM fine-tune candidate, reproduction commands, and
limitations.

## Ratchet-LM quickstart

Ratchet-LM implements exact gated Bayesian-linear-regression cores with a
chunked Cholesky kernel and a hybrid transformer trunk. Its 50,000-step
TinyBrain run processed 102M target tokens and scored **1.306702 NLL** on the
shared 256-batch ARC holdout, versus **1.411875** for the transformer on the
same stream.

```bash
PYTHONPATH=src python -m weird_lms.ratchet_train \
  --output-dir runs/ratchet/tinybrain --steps 50000 \
  --batch-size 8 --seq-len 256 --d-model 192 --n-layers 4 \
  --n-heads 4 --d-ff 768 --d-head 48 --d-value 48 \
  --chunk-size 64 --n-banks 1 --bank-rho-min .95 --attn-every 2 \
  --device cuda
```

A hybrid Muon/AdamW variant, an optional chunked BOCPD regime mixture, and an
opt-in full centered multinomial Böhning output posterior are also implemented
and were pretrained on the same TinyBrain stream.  Their final 50,000-step
checkpoints scored **1.221776 NLL** (Muon), **1.210308 NLL** (BOCPD), and
**1.225241 NLL** (Böhning) on the shared 256-batch ARC holdout, versus
**1.306702** for the AdamW Ratchet run and **1.411875** for the transformer.
The Böhning run did not use BOCPD; its whole-batch update and other limitations
are documented in the Ratchet guide.  See
[`runs/ratchet/README.md`](runs/ratchet/README.md) for the commands, numerical
audits, resume rules, evaluation utility, and implementation scope.

## Long-context and throughput screen

[`runs/context-throughput/`](runs/context-throughput/) tests the preserved
checkpoints at 512/1024/2048 tokens, measures training throughput, and screens
BF16, chunk-size, and compilation optimizations.  Ratchet-Muon remained ahead
in the small extension/fine-tune probe, while the transformer was substantially
faster.  The run recommends a target-context transformer for the main SFT+RL
line and retains Ratchet-Muon as an SFT-only quality branch; see its
[summary](runs/context-throughput/SUMMARY.md) and
[protocol](runs/context-throughput/README.md) for limitations.

## ARC-LM update audit

After `python -m pip install -e .` (or with `PYTHONPATH=src`), compare the local
contrastive delta with the exact autograd descent for one real batch:

```bash
python -m arc_lm.audit \
  --checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
  --data /path/to/tinybrain_pretrain.jsonl --seq-len 33 --device cuda
```

The audit is research-only; training remains no-backprop. See
[`runs/arc-lm/docs/UPDATE_AUDIT.md`](runs/arc-lm/docs/UPDATE_AUDIT.md) for the
reference definition and measured findings.

## Layout

- `runs/transformer/` — the conventional transformer baseline, shared held-out comparison, reproduction guide, and findings.
- `runs/ratchet/` — the exact-core Ratchet-LM implementation notes, TinyBrain run, numerical audit, screening results, and shared evaluation.
- `runs/btlm/` — reusable BTLM design notes, stable TinyBrain run, and aggressive regularization ablation.
- `runs/arc-lm/` — ARC-LM TinyBrain runs, the canonical and candidate checkpoints, update-fidelity probes, and design/training/audit documentation.
- `runs/deltalm/` — the migrated DeltaLM TinyBrain small and proper experiments, plus the original design and findings documentation.
- `runs/` also holds run-specific scripts and configs alongside their artifacts.
- `data/` — shared large datasets and caches.
- `src/weird_lms/` — reusable BTLM, transformer, and Ratchet-LM models, TinyBrain data pipelines, resumable trainers, evaluators, core audit, and shared comparison utilities.
- `src/arc_lm/` — ARC-LM model, no-backprop contrastive updates, offline data pipeline, trainer, autograd update audit, and fixed-split evaluator.
- `tests/` — tests.

Every actual run directory has a short `SUMMARY.md`. See [the run index](runs/README.md) for a quick overview.

## Migrated and excluded runs

Migrated:

- All ARC-LM runs, now stored under `runs/arc-lm/`.
- DeltaLM `runs/tinybrain_small/`, including its GPU run and CPU benchmark.
- DeltaLM `runs/tinybrain_proper/`, including both the stabilized and diverged runs and their prepared data.

The historical DeltaLM `runs/base_tinybrain/` checkout, including `long_24k`, was not migrated. The new self-contained transformer baseline in this repository is under `runs/transformer/`; it does not depend on that missing checkout.

## Source-path compatibility

ARC-LM's implementation is now integrated in `src/arc_lm/`; its checkpoints and run artifacts live in `runs/arc-lm/`. The old sibling `ARC-LM/outputs` path is not required.

Local-only symlinks preserve the original DeltaLM paths used by its source checkout:

- `DeltaLM/runs/tinybrain_small` → `WeirdLMs/runs/deltalm/tinybrain_small`
- `DeltaLM/runs/tinybrain_proper` → `WeirdLMs/runs/deltalm/tinybrain_proper`

These symlinks are not versioned. They also keep the excluded baseline's existing path to the shared `tinybrain_proper/data` directory working. Inside the migrated DeltaLM experiments, relative aliases named `run` and `run_diverged` likewise preserve the original leaf paths while the actual directories use descriptive names (`gpu_200`, `stable_23318`, and `diverged_24086`).

## Artifact storage

Checkpoints, prepared NumPy arrays, and caches are gitignored. Text configs, metrics, summaries, findings, and `SUMMARY.md` files are intended to be versioned. Run-specific prepared data remains beside the relevant experiment rather than in the shared `data/` directory.
