# Conventional transformer baseline

The reusable implementation is in `src/weird_lms/transformer.py`; training and
fixed-split evaluation are in `transformer_train.py`, and the multi-checkpoint
comparison is in `compare.py`.

The default model is a pre-norm decoder-only transformer with causal
scaled-dot-product attention, learned token/position embeddings, GELU feed-forward
blocks, and an untied output head. Its 1,927,680 parameters are close to the
1,902,081 parameters in the canonical ARC-LM TinyBrain checkpoint. The default
TinyBrain run uses the same byte vocabulary (0–255 plus EOS 256), record split,
and packed training stream as ARC-LM.

## Train

From the repository root, install the package or use `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m weird_lms.transformer_train \
  --output-dir runs/transformer/tinybrain \
  --steps 50000 --batch-size 8 --seq-len 256 \
  --d-model 192 --n-layers 4 --n-heads 4 --d-ff 768 --dropout 0 \
  --lr .0003 --min-lr .00003 --warmup-steps 2000 \
  --weight-decay .1 --grad-clip 1 \
  --eval-records 256 --eval-batches 16 --eval-batch-size 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 100 \
  --device cuda --generate-tokens 64
```

Basalt normally occupies most of the GPU. Use the blocking helper for a GPU run;
do not leave the helper backgrounded between tool calls:

```bash
PYTHONPATH=src ~/Projects/basalt-unload/basalt-gpu \
  python -m weird_lms.transformer_train [the arguments above]
```

The preserved run used exactly the command above. It processed 102M target
tokens and took about 286 seconds of training-loop time. The source JSONL is
resolved from the local Hugging Face cache; pass `--data` for another local
copy. The first ARC-style offset index is cached under `data/.arc_cache/`.

## Resume

`--steps` is the total target step, not an additional segment length. Keep the
dataset, batch size, sequence length, seed, shuffle, and split settings unchanged;
the trainer checks the saved data signature and rejects shape changes.

```bash
PYTHONPATH=src python -m weird_lms.transformer_train \
  --resume runs/transformer/tinybrain/latest.pt \
  --output-dir runs/transformer/tinybrain --steps 60000 --device cuda
```

Checkpoints contain model weights, AdamW moments, packed-stream state, data
signature, and Torch CPU/CUDA RNG state. Only load checkpoints from trusted
sources. The learning-rate schedule is computed from the requested total step,
so use the same total schedule when exact continuation matters.

## Evaluate and compare

The trainer writes a 16-batch fixed validation result to `evaluation.json`.
For the shared, genuinely held-out comparison used in this run:

```bash
PYTHONPATH=src ~/Projects/basalt-unload/basalt-gpu \
  python -m weird_lms.compare \
    --transformer-checkpoint runs/transformer/tinybrain/final.pt \
    --arc-checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
    --arc-candidate-checkpoint runs/arc-lm/tinybrain-update-ft/final.pt \
    --btlm-checkpoint runs/btlm/tinybrain/final.pt \
    --eval-batches 256 --eval-batch-size 4 --seq-len 256 \
    --device cuda --output runs/transformer/tinybrain/comparison.json
```

ARC-LM and the transformer hold out the ARC record split. BTLM used a different
random-access stream, so the comparison replays its fresh 1,000-step training
and training-time validation streams and removes the two ARC-validation records
that BTLM actually read. The remaining
254 records are held out from all three byte-level models. The output records the
excluded IDs and a hash of the evaluation indices. A resumed BTLM checkpoint needs
its original initial stream RNG state and is deliberately rejected by this
automatic overlap check rather than guessed about.

See [findings](docs/FINDINGS.md) for the measured table and limitations.

## Tests

```bash
PYTHONPATH=src pytest -q tests/test_transformer.py
PYTHONPATH=src pytest -q
```
