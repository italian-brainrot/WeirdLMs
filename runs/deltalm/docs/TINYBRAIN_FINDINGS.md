# TinyBrain DeltaLM small-run findings

Date: 2026-12-19 (UTC)

## What was run

This was a bounded pretraining smoke experiment for the DeltaLM implementation
in this repository, not a full TinyBrain pretraining run.

- **Model:** DeltaLM, initialized from scratch with the closed-form LT-RLS
  update (no backpropagation).
- **Dataset:** `exnivo/tinybrain-base`, cached as
  `datasets--exnivo--tinybrain-base`, revision
  `a2afb21de9f2c990212bc745d866cbe2878f744a`.
- **Cached source:** `tinybrain_pretrain.jsonl`, 8,151,321,667 bytes. A full
  streaming line count found 3,013,308 JSONL records. Only a bounded prefix was
  read; no network access or additional dataset download was used.
- **Tokenizer:** the already-cached `bert-base-uncased` tokenizer, vocabulary
  size 30,522. This keeps the full vocabulary output head practical for a small
  GPU run. TinyBrain does not include a tokenizer in its cached snapshot. BERT
  lowercases text and is therefore a task-specific choice, not a claim about the
  best tokenizer for the full corpus.
- **Prepared slice:** 99 records, 65,536 tokens, packed into 508 rows of 129
  tokens (128 next-token targets per row). The deterministic split contains 457
  training rows and 51 validation rows.
- **Model shape:** 8,206,848 parameters; `d_model=128`, 2 layers, 4 heads,
  `d_ff=512`, sequence length 129, batch size 2.
- **Training:** 200 updates, 51,200 target tokens total. TF32 was enabled for
  CUDA matrix multiplication. The run used the `pytorch314` conda environment
  and was launched through `~/Projects/basalt-unload/basalt-gpu`.
- **Environment:** Python 3.14.10, PyTorch 2.15.0+cu134, Transformers 5.22.1,
  Datasets 5.2.0, CUDA 13.4, NVIDIA GeForce RTX 5070 Ti Laptop GPU. No packages
  were installed and the uv environment was not used.

The source data is a prefix of the cached JSONL, not a random sample of all
3 million records. The train/validation split is by packed sequence, so it is
not a document-independent or full-corpus generalization evaluation.

## Issue found and fixed

A one-step smoke test exposed a head-update shape bug in
`deltalm/deltalm.py`:

- `head.weight` is an `nn.Linear` parameter with shape `(vocab, d_model)`.
- The least-squares statistics use `U = head.weight.t()` with shape
  `(d_model, vocab)`.
- The computed head delta was initially left in `(d_model, vocab)` orientation,
  so `apply_update` failed with a shape mismatch.

The update construction now transposes only the head delta back to
`(vocab, d_model)`. Other parameter updates retain their original orientation.
Regression tests cover both direct and accumulated updates, including the head
shape and finite parameter values.

After the fix, direct updates, accumulated updates, generation, CUDA execution,
checkpoint save, and checkpoint resume all completed successfully.

## Results

The final canonical run is in `runs/tinybrain_small/run/`.

| Step | Evaluation train loss | Validation loss |
|---:|---:|---:|
| 0 (initial) | 10.420929 | 10.440546 |
| 20 | 10.232638 (update batch) | 10.325895 |
| 40 | 10.257761 (update batch) | 10.217366 |
| 60 | 10.035315 (update batch) | 10.071367 |
| 80 | 9.942622 (update batch) | 9.939462 |
| 100 | 9.800215 (update batch) | 9.831825 |
| 120 | 9.855543 (update batch) | 9.752988 |
| 140 | 9.778114 (update batch) | 9.685763 |
| 160 | 9.634186 (update batch) | 9.611354 |
| 180 | 9.633213 (update batch) | 9.535916 |
| 200 (final fixed evaluation) | 9.281020 | 9.484760 |

The per-update training losses are measured on different shuffled batches and
are not directly comparable to the fixed evaluation-train loss. The validation
loss decreased by **0.955786 nats** over the run. Validation perplexity decreased
from approximately **34,219** to **13,158**; the uniform-vocabulary reference is
30,522. All 200 update losses and all checkpoint tensors were finite.

The addressing reconstruction MSE fell from 0.825781 on the first update to
0.036178 on the last (minimum observed: 0.024471), while remaining finite.

Peak PyTorch allocated GPU memory was approximately **170.28 MiB**. After
`basalt-gpu` unloaded inference, `nvidia-smi` reported 42 MiB used out of 12,227
MiB. The median reported update time after warm-up was about **7.6 ms** for this
small shape with TF32; this is not a throughput estimate for larger models.
The complete wrapper invocation exited successfully after about 5 seconds.

### Generation check

Twelve-token samples were generated with temperature 1.0 and `top_k=50`:

```text
Prompt: The mitochondria is
Completion: a circling in thehak can be, the farm đ a

Prompt: Recursion with the Y Combinator
Completion: perch ). this latterlaus infirmary crack to the hum the
```

These samples are not coherent language. The loss trend is a useful engineering
signal, but it is not evidence that the model is ready for useful generation.

## CPU smoke-test benchmark (no Basalt unload)

The same 200-update workload was also run on CPU with `CUDA_VISIBLE_DEVICES=""`,
24 CPU threads, and generation disabled. No `basalt-gpu` command was invoked.
The exact command was equivalent to:

```bash
DEVICE=cpu SKIP_SAMPLES=1 scripts/run_tinybrain_small.sh
```

Measured results:

- **17.29 s end-to-end** for 200 updates and 51,200 target tokens.
- **11.59 s** spent in the measured update sections; the remaining time covers
  startup, evaluation, and checkpointing.
- Median warm update time: **48.6 ms**.
- Update-only throughput: **17.26 updates/s**, or **4,418 target tokens/s**.
- End-to-end throughput including startup/evaluation/checkpointing:
  **11.57 updates/s**, or **2,961 target tokens/s**.
- Peak RSS was approximately **815 MiB (0.80 GiB)**.
- Final validation loss was **9.484797**, essentially the same as the GPU run
  (small CPU/GPU numerical differences).

For comparison, the earlier GPU metrics give approximately **108.96 updates/s**
and **27,893 target tokens/s** in the update sections. Thus the GPU has about
**6.3× higher raw update throughput**, but the CPU run avoids the multi-minute
Basalt reload/prefill cycle and leaves the GPU out of the smoke test. The earlier
GPU wall time also included generation, while this CPU benchmark disabled it,
so their end-to-end wall times are not a strict apples-to-apples benchmark.

**Recommendation:** CPU is a good choice for tiny smoke tests when Basalt reload
overhead dominates; GPU remains preferable for raw training throughput and
larger models.

## Viability assessment

**Engineering viability: yes at smoke scale.** After the head fix, the model
trains stably on GPU, uses very little memory at this shape, saves/resumes a
checkpoint, and shows a consistent validation-loss improvement.

**Practical language-model viability: not established / not yet viable for
useful output.** The run covers only 65,536 prepared tokens and 200 updates,
with high validation perplexity and incoherent samples. It cannot distinguish
full-corpus scaling behavior from memorization of this small, homogeneous
prefix. A larger, more diverse token sample and a document-held-out validation
set are needed before drawing conclusions about the architecture at scale.

Recommended next experiments:

1. Prepare a larger random or stratified slice and hold out whole documents.
2. Train for several epochs while monitoring validation loss and coherent
   generation; tune `damping`, `branch_gain`, and addressing hyperparameters if
   the curve plateaus or diverges.
3. Compare against a small backprop transformer baseline on the same tokens and
   tokenizer.
4. Evaluate longer-context behavior and downstream tasks before scaling up.

## Reproduce

From the project root:

```bash
# Uses the pytorch314 interpreter and basalt-gpu; reads only local HF cache data.
scripts/run_tinybrain_small.sh

# Regression tests (CPU is sufficient).
/run/media/qq/Ext2TB/Storage/miniconda/envs/pytorch314/bin/python \
  -m unittest discover -s tests -v
```

The wrapper accepts `PYTHON`, `BASALT_GPU`, `DEVICE`, `DATA_DIR`, `RUN_DIR`,
`MAX_RECORDS`, `MAX_TOKENS`, `STEPS`, `TOKENIZER`, `EVAL_EVERY`, `EVAL_BATCHES`,
`SAVE_EVERY`, and `SKIP_SAMPLES` overrides. For CPU-only smoke tests, use
`DEVICE=cpu SKIP_SAMPLES=1`; this hides CUDA, uses separate default output
`runs/tinybrain_small/cpu_run`, and does not invoke Basalt. Keep the GPU training
command in
the foreground: `basalt-gpu` must keep inference unloaded for the whole job.

To continue from the saved checkpoint (use a new output directory if you want to
preserve the original metrics):

```bash
export HF_HOME=/run/media/qq/Ext2TB/Storage/models/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
~/Projects/basalt-unload/basalt-gpu \
  /run/media/qq/Ext2TB/Storage/miniconda/envs/pytorch314/bin/python \
  scripts/train_tinybrain.py \
  --config configs/tinybrain_small.json \
  --data-dir runs/tinybrain_small/data \
  --output-dir runs/tinybrain_small/run_continued \
  --resume runs/tinybrain_small/run/checkpoint.pt \
  --steps 400
```

### Artifacts

- `runs/tinybrain_small/data/metadata.json` — source, tokenizer, and split metadata
- `runs/tinybrain_small/run/checkpoint.pt` — final model and configuration
- `runs/tinybrain_small/run/metrics.jsonl` — initial, per-update, and final metrics
- `runs/tinybrain_small/run/summary.json` — final summary and generation samples
- `runs/tinybrain_small/run/run_config.json` — resolved run/model configuration
- `runs/tinybrain_small/run/samples.json` — generation samples
- `runs/tinybrain_small/final_run.log` — complete GPU wrapper log
- `runs/tinybrain_small/cpu_benchmark_200/metrics.jsonl` — CPU benchmark metrics
- `runs/tinybrain_small/cpu_benchmark_200.log` — CPU wall-time and update log

`runs/` is ignored by git so checkpoints and token arrays are not committed.
The scripts, config, tests, and this findings document are intended to be
committed for future sessions.

## Larger 10-minute GPU pretraining run

### Data and model

The longer run uses a **uniform random record sample across the full cached
TinyBrain JSONL**, rather than the prefix used for the smoke test. The sampler
made two streaming passes over the 8.15 GB file and selected 131,072 candidate
records; 50,394 records were needed to reach the token bound.

- Prepared tokens: **33,554,432** (33.55 million tokens).
- Packed sequences: **130,561**, each 257 tokens / 256 prediction targets.
- Split: **117,505 train** and **13,056 validation** sequences.
- Tokenizer: cached BERT, vocabulary size 30,522.
- Model: **18,772,992 parameters**, `d_model=256`, 4 layers, 8 heads,
  `d_ff=1024`, batch size 4, maximum sequence length 257.
- The run used TF32 on the RTX 5070 Ti through `basalt-gpu`.

### Divergence found and fixed

The first longer attempt used the smoke-run learning settings (`damping=0.3`,
`branch_gain=0.5`). It initially improved, but validation loss bottomed around
6.89 near step 4,400 and then diverged, ending at **59.31** after 24,086 updates.
Parameter norms grew into the thousands. That failed run is preserved in
`runs/tinybrain_proper/run_diverged/` and `diverged_run.log`.

Following the repository's stability guidance, the final run uses
`damping=0.1` and `branch_gain=0.25`. A 6,000-step ablation confirmed the
improvement before the full run. The trainer now also tracks a best-validation
checkpoint and saves the final checkpoint before optional evaluation/generation.

### Final stabilized run

- Training loop: **570.02 seconds**; complete wrapper invocation: **9m37s**.
- Completed updates: **23,318**.
- Target tokens processed: **23,877,632**, approximately **0.794 epoch** of the
  prepared training sequences. This is still a slice of TinyBrain, not a full
  corpus run.
- Initial validation loss: **10.4542**.
- Final validation loss: **6.0767** (perplexity approximately **435.6**).
- Best validation loss: **6.0505** at step **22,600** (perplexity approximately
  **424.3**).
- Update-only throughput: **42.64 updates/s**, **43,661 target tokens/s**.
- Throughput over the complete training loop: **40.91 updates/s**, **41,889
  target tokens/s**.
- Peak PyTorch allocated GPU memory in the metrics: approximately **416.7 MiB**.
- Final samples remain incoherent and are not sufficient to claim practical
  language-model viability.

### Checkpoints and reproduction

The final state was saved and verified at **step 23,318**:

- `runs/tinybrain_proper/run/checkpoint.pt` — exact final checkpoint.
- `runs/tinybrain_proper/run/best_checkpoint.pt` — best validation checkpoint at
  step 22,600.
- `runs/tinybrain_proper/run/metrics.jsonl` — complete metric history.
- `runs/tinybrain_proper/run/summary.json` — final summary.
- `runs/tinybrain_proper/stable_run.log` — complete successful wrapper log.

Both checkpoint files were loaded and checked for finite tensors. The proper-run
wrapper verifies the final checkpoint automatically after training.

```bash
# Reuse the prepared random slice and run the timed GPU job.
SKIP_PREPARE=1 scripts/run_tinybrain_proper.sh

# Or regenerate the random slice before training.
scripts/run_tinybrain_proper.sh
```

The wrapper accepts `MAX_SECONDS`, `STEPS`, `RESUME`, `SKIP_PREPARE`, and
`SKIP_SAMPLES` overrides. `MAX_SECONDS=570` is the default training-loop limit;
the final checkpoint is saved on both step-budget completion and a clean time
limit stop.
