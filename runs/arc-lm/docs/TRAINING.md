# TinyBrain training workflow

## 1. Environment and data

From the WeirdLMs repository root, install the editable package if it is not
already installed (or prefix commands with `PYTHONPATH=src`):

```bash
python -m pip install -e .
conda run -n pytorch314 python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
conda run -n pytorch314 python -m pytest -q
```

The trainer uses the cached `exnivo/tinybrain-base` snapshot under `HF_HOME` by
default and does not contact the network. Pass `--data /path/to/tinybrain_pretrain.jsonl`
or a directory containing that file for a local dataset. The byte tokenizer uses
IDs 0–255 plus EOS ID 256. The first run builds a memory-mapped byte-offset index
under `.arc_cache/`; subsequent runs reuse it.

The train/validation split is a deterministic random record split. Validation
records are disjoint from training records. `--eval-records` controls the size of
the reserved split, `--eval-batches` the fixed number of validation batches, and
`--eval-batch-size` can differ from the training batch size. This makes batch-size
ablations use identical validation tensors.

## 2. Quick smoke test

A small CPU run exercises the model, adaptive optimizer, output-bias initialization,
checkpointing, and generation without using the GPU:

```bash
conda run -n pytorch314 python -m arc_lm.train \
  --steps 2 --batch-size 1 --seq-len 16 \
  --d-model 16 --n-layers 2 --free-sweeps 4 --nudge-sweeps 2 \
  --eval-records 16 --eval-batch-size 1 --eval-batches 1 \
  --eval-every 1 --checkpoint-every 1 --log-every 1 \
  --optimizer adam --adam-lr .001 --trust .01 --w-trust .0005 \
  --init-output-bias --bias-init-records 16 \
  --output-dir /tmp/arc-lm-smoke --device cpu
```

For a fresh full-size run, the recommended settings are batch size 8, sequence
length 256, width 256, four attractor layers, and `--pole-set rich`.

## 3. Reproduce the canonical pretraining schedule

The supplied artifact is `runs/arc-lm/tinybrain-pretrained/final.pt`; you do not need
to retrain it. The following commands reproduce the equivalent uninterrupted
schedule in a separate directory. The supplied artifact was produced in
resumable segments, as described below.

**GPU note:** Basalt normally occupies most of the 12 GiB card. Run every GPU
command in the foreground through the provided helper. Do not background the
helper; Basalt can reload inference between commands and take the memory needed
by training.

```bash
$HOME/Projects/basalt-unload/basalt-gpu \
  conda run -n pytorch314 python -m arc_lm.train \
  --steps 10000 --batch-size 8 --seq-len 256 \
  --d-model 256 --n-layers 4 --pole-set rich \
  --gain 0.60 --damping 0.60 --free-sweeps 32 --nudge-sweeps 16 \
  --beta 0.20 --optimizer adam --adam-lr .001 \
  --trust .01 --w-trust .0005 --init-output-bias --bias-init-records 4096 \
  --eval-records 256 --eval-batch-size 4 --eval-batches 16 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 1000 \
  --output-dir runs/arc-lm/repro-pretrained --cache-dir .arc_cache \
  --device cuda --generate-prompt 'The mechanism is' --generate-tokens 32
```

Then resume to the total target steps with the lower learning rates. Omit
`--init-output-bias` on every resume; the saved weights already contain the
initialized bias. `--pole-set` may also be omitted because the checkpoint config
is authoritative and the trainer infers it.

```bash
$HOME/Projects/basalt-unload/basalt-gpu \
  conda run -n pytorch314 python -m arc_lm.train \
  --resume runs/arc-lm/repro-pretrained/latest.pt --steps 25000 \
  --batch-size 8 --seq-len 256 --optimizer adam --adam-lr .0003 \
  --trust .01 --w-trust .0005 \
  --eval-records 256 --eval-batch-size 4 --eval-batches 16 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 1000 \
  --output-dir runs/arc-lm/repro-pretrained --cache-dir .arc_cache --device cuda
```

Repeat the same resume command with `--steps 35000 --adam-lr .0001`, and finally
`--steps 50000 --adam-lr .00005`. Each `--steps` value is the **total** target
step, not an additional segment length. The resulting schedule is:

| Total steps | Adam LR | Target tokens in segment |
|---:|---:|---:|
| 10,000 | 0.001 | 20,400,000 |
| 25,000 | 0.0003 | 30,600,000 |
| 35,000 | 0.0001 | 20,400,000 |
| 50,000 | 0.00005 | 30,600,000 |

The supplied run used the same schedule in separate output directories and then
copied the verified final model/optimizer state to `runs/arc-lm/tinybrain-pretrained/`.

## 4. Resume rules and checkpoint contents

A resume requires the same dataset, batch size, sequence length, seed, shuffle,
and train/validation split. The trainer rejects an optimizer mismatch. Adam
checkpoints must contain their optimizer state; legacy SGD checkpoints remain
loadable and default to `optimizer_name='sgd'`.

`latest.pt` and `final.pt` contain:

- model config and weights (including the optional output bias and pole list);
- model step and data-stream epoch/position/buffer state;
- Torch CPU/CUDA RNG states;
- `optimizer_name` and, for Adam, first/second moments and optimizer step;
- data signature and training arguments.

Only load checkpoints from a trusted source: the structured checkpoint loader
uses `torch.load(..., weights_only=False)`. `load_checkpoint()` restores the model
for inference; use the CLI `--resume` path to restore optimizer/data state for
further training.

`--pole-set` defaults to the checkpoint's basis on resume. Explicitly requesting
a different basis is rejected rather than silently ignored. `--init-output-bias`
is only valid for a fresh run.

Update and forward hyperparameters can also be changed deliberately on resume:
`--beta`, `--free-sweeps`, `--nudge-sweeps`, `--gain`, `--damping`,
`--logit-scale`, `--two-sided`/`--one-sided`, and `--weight-clip`. Omitted flags
inherit the checkpoint value; explicitly supplied flags are applied to the loaded
config and recorded in the new checkpoint. For example, add
`--beta .05 --nudge-sweeps 24` to a resume command to test a lower-bias nudge.
Shape-changing options such as width, depth, trace chunk size, vocabulary, and output-bias
presence remain defined by the checkpoint; explicitly requesting a different
shape/buffer size or adding an output bias is rejected rather than silently ignored.

## 5. Generate

```bash
conda run -n pytorch314 python -m arc_lm.generation \
  runs/arc-lm/tinybrain-pretrained/final.pt \
  'The mechanism is' --n-new 64 --temperature 0.7 --top-k 50 --device cuda
```

For greedy decoding, use `--top-k 1`. Generation uses the same per-position
relaxation, drive, and readout as the training forward pass. Sampling is
stochastic; CPU/GPU floating-point kernels can also produce different samples.
The canonical checkpoint is a pretraining starting point, not a guarantee of
coherent generation.

## 6. Indexing and outputs

To rebuild the offset index after a dataset change or a partial cache write:

```bash
conda run -n pytorch314 python -m arc_lm.train \
  --rebuild-index --steps 0 --device cpu --output-dir /tmp/arc-index-smoke
```

Each output directory contains `latest.pt`, `final.pt`, `metrics.jsonl`,
`summary.json`, and optionally `generation.txt`. Checkpoints (`*.pt`) and
`.arc_cache/` are ignored by Git; checkpoints are local artifacts, not committed
binaries. Text metrics and summaries are intended to be versioned.
`summary.json`'s `elapsed_sec` describes the latest training segment on a resumed
run, while `tokens_trained` and `steps_completed` are cumulative. The full
segmented log is in `metrics.jsonl`.

## 7. Historical baseline

`runs/arc-lm/tinybrain-lr02/final.pt` is the earlier 20,000-step, default-pole,
conservative-SGD checkpoint. It is retained for comparison, not as the canonical
SFT starting point. Its original reproduction command used `--optimizer sgd`
(the default), `--lr 0.2 --trust 0.02`, batch size 4, and the six default poles.
See [FINDINGS.md](FINDINGS.md) for the measured comparison and the reasons the
new schedule was selected.

## 8. Update audit and evaluation

Use [UPDATE_AUDIT.md](UPDATE_AUDIT.md) for the exact batch-reference definition
and measured update findings. The commands are:

```bash
python -m arc_lm.audit --checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
  --data /path/to/tinybrain_pretrain.jsonl --seq-len 33 --device cuda
python -m arc_lm.evaluate --checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
  --data /path/to/tinybrain_pretrain.jsonl --eval-batches 256 --device cuda \
  --output /tmp/arc-evaluation.json
```

The evaluator infers sequence length, split size, seed, and evaluation batch
size from the checkpoint's training arguments unless explicitly overridden.

## 9. Repository layout

```text
src/arc_lm/arc_lm.py    model, fixed traces, contrastive updates, adaptive optimizer
src/arc_lm/data.py      byte tokenizer, JSONL index, packed resumable stream
src/arc_lm/train.py     training CLI, prior initialization, checkpoints, validation
src/arc_lm/audit.py     independent autograd batch-update reference and diagnostics
src/arc_lm/evaluate.py  fixed-split checkpoint evaluator
src/arc_lm/generation.py  checkpoint generation CLI
tests/                  numerical, optimizer, audit, generation, and data tests
runs/arc-lm/            checkpoints, metrics, summaries, and findings
```
