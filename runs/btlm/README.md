# BTLM — Boosted-Tree Language Model

BTLM is a byte-level autoregressive LM that learns without backpropagation or a
weight optimizer. A closed-form interpolated n-gram model supplies the initial
distribution. Multi-output histogram regression trees then boost a frozen
`{-1,+1}` output code using Newton leaf values and XGBoost-style split gains.
The fixed feature map contains causal n-gram statistics, hashed context,
copy/induction features, base-model confidence, and fixed random-projection
bags.

The reusable implementation is in `src/weird_lms/btlm.py`; TinyBrain data
handling is in `data.py`, training in `btlm_train.py`, and evaluation in
`btlm_eval.py`.

## Implementation notes

The supplied design was executed rather than copied verbatim. In addition to
its noted dead line, the implementation fixes device placement of buffers,
depthwise causal convolutions, PAD candidate indexing, duplicate-candidate
probability mass, copy-feature position broadcasting, histogram accumulation,
soft-target shapes, and CPU/CUDA RNG checkpoint portability. Most importantly,
each batch is scored with the count base from **before** that batch; counts are
updated after tree fitting. This prevents a target token from leaking into its
own boosting offset.

The original `eta=0.3`, deep-tree regime was unstable on TinyBrain. The stable
run uses strong shrinkage (`eta=0.003`, depth 4, two trees per update, capped
leaves). See [findings](docs/FINDINGS.md) for the ablation.

## Data

By default the trainer resolves the local `exnivo/tinybrain-base` snapshot under
`HF_HOME`; it does not download anything. Pass `--data /path/to/tinybrain_pretrain.jsonl`
or set `TINYBRAIN_PATH` to use another local copy. The first run builds a
46 MB offset index under `data/.btlm_cache/`; subsequent runs reuse it. The
source JSONL is read-only. UTF-8 bytes use IDs 0–255 and EOS uses ID 256.
Training and validation are disjoint record splits.

## Train

From the repository root (the package can also be installed with
`python -m pip install -e .`):

```bash
PYTHONPATH=src python -m weird_lms.btlm_train \
  --cache-dir data/.btlm_cache \
  --output-dir runs/btlm/tinybrain \
  --steps 1000 --batch-size 4 --seq-len 256 \
  --eval-records 256 --eval-batches 8 --eval-batch-size 2 \
  --eval-every 100 --checkpoint-every 100 --log-every 100 \
  --device cuda --max-depth 4 --trees-per-update 2 \
  --eta .003 --ngram-bits 18 --base-candidates 384 \
  --min-child-samples 32 --max-leaf-value .2 \
  --l2 4 --gamma .5 --chunk-tokens 2048 --max-pair-len 1024
```

On a machine where the local inference server occupies the GPU, use the provided
blocking helper (do not background it across tool calls):

```bash
PYTHONPATH=src ~/Projects/basalt-unload/basalt-gpu \
  python -m weird_lms.btlm_train [the arguments above]
```

`latest.pt` contains model, data-stream RNG, step, and token-count state.
`--steps` is the total target step on resume; keep the dataset, seed, sequence
length, and evaluation split unchanged:

```bash
PYTHONPATH=src python -m weird_lms.btlm_train \
  --resume runs/btlm/tinybrain/latest.pt --steps 2000 \
  --output-dir runs/btlm/tinybrain --device cuda \
  --cache-dir data/.btlm_cache --batch-size 4 --seq-len 256 --seed 1337 \
  --eval-records 256 --eval-batches 8 --eval-batch-size 2 \
  --eval-every 100 --checkpoint-every 100 --log-every 100
```

Model hyperparameters are authoritative from the checkpoint on resume. Checkpoints
use `torch.load(..., weights_only=False)` and should only be loaded from trusted
sources.

## Evaluate and generate

```bash
PYTHONPATH=src python -m weird_lms.btlm_eval \
  runs/btlm/tinybrain/final.pt --eval-batches 64 \
  --eval-batch-size 2 --seq-len 256 --base-only \
  --generate-tokens 32 --device cuda
```

This writes `evaluation.json` and `generation.txt` beside the checkpoint. The
saved run's larger evaluation used 64 fixed batches (32,640 target tokens).

## Results and limitations

The stable 1,000-step run has 1,020,000 target tokens and 2,000 trees. On the
larger held-out evaluation its NLL is **2.188344** (3.157113 bits/byte), versus
**2.296470** for the count base alone. Generation is still mostly gibberish;
this is a research architecture, not a transformer replacement. Fixed features,
the low-rank output code, and additive-only trees remain the main limitations.
See [the run summary](tinybrain/SUMMARY.md) and [findings](docs/FINDINGS.md).
