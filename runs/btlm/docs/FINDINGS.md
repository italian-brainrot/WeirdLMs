# BTLM TinyBrain findings

## Measured runs

All metrics below are byte NLL (nats/byte); bits/byte is NLL divided by
`ln(2)`. The training log's validation set is eight fixed batches (4,080 target
tokens). The larger evaluation uses 64 fixed batches (32,640 target tokens),
with 256 held-out JSONL records and sequence length 256. These values are not
directly comparable with metrics logged by the ARC-LM or DeltaLM runs, whose
evaluation batches differ.

| Run | Steps / target tokens | Trees | Validation NLL | Bits/byte |
|---|---:|---:|---:|---:|
| Stable `tinybrain`, training-log eval | 1,000 / 1,020,000 | 2,000 | **2.086157** | **3.009689** |
| Stable `tinybrain`, 64-batch eval | 1,000 / 1,020,000 | 2,000 | **2.188344** | **3.157113** |
| Stable count base only, 64-batch eval | same data stream | 0 | 2.296470 | 3.313106 |
| Aggressive `tinybrain_aggressive`, training-log eval | 1,000 / 1,020,000 | 2,000 | 3.299970 | 4.760851 |
| Aggressive, 64-batch eval | 1,000 / 1,020,000 | 2,000 | 3.496468 | 5.044337 |

The initial uniform model has NLL 5.549076 on the training-log validation set.
The stable run improves monotonically at the logged checkpoints from 2.296978
at step 100 to 2.086157 at step 1,000. On the larger evaluation, the tree
ensemble improves over its count base by about 0.108 nats/byte. The aggressive
run's count base has the same 2.296470 result because both runs consume the same
data stream and update counts independently of tree hyperparameters; its trees
are actively harmful.

## Why the shrinkage changed

The original design defaults (`eta=0.3`, depth 6, four trees/update) were too
aggressive for this online TinyBrain stream. A 10-step identical-batch sweep
showed validation NLL rising to 18.08 with those defaults. Lower-rate runs were
stable, and a 300-step sweep gave:

| Configuration | 300-step validation NLL |
|---|---:|
| `eta=.01`, depth 3, one tree, stronger L2 | 2.2054 |
| `eta=.003`, depth 4, two trees, leaf cap .2 | **2.1807** |
| `eta=.01`, depth 2, one tree, strong L2/gamma | 2.2223 |
| `eta=.03`, depth 2, one tree, strong L2/gamma | 2.2331 |

The selected stable configuration is therefore `eta=.003`, depth 4, two
trees/update, `min_child_samples=32`, `max_leaf_value=.2`, `l2=4`, and
`gamma=.5`. The aggressive run is retained as `tinybrain_aggressive` to make the
regularization ablation visible rather than hiding the failed configuration.

## Correctness work performed

- Registered fixed tensors as buffers so `.to()` and checkpoints preserve them.
- Made random projections depthwise, strictly causal convolutions.
- Masked internal PAD candidates and summed duplicate candidate probabilities;
  verified base probabilities sum to one.
- Fixed copy/induction position broadcasting and support for more n-gram orders
  than categorical context features.
- Fixed surface-code accumulation and histogram `index_add_` shapes.
- Included the parent term and gamma in split gain; verified batched tree
  inference equals single-tree traversal.
- Used pre-update count statistics for each batch's features and boosting
  offset, then updated counts after fitting, avoiding target leakage.
- Fixed soft-target vocabulary shaping and made model RNG state portable between
  CPU and CUDA checkpoints.

Regression tests cover these paths in `tests/test_btlm.py` and `tests/test_data.py`.

## Generation and limitations

A 32-token sample from prompt `The mechanism is` was:

```text
s iwsa wloewso nmoetthee daitnsa
```

It is not fluent text. BTLM has no learned representations or attention, its
output correction has a low-rank code, and old trees cannot be revised. The
online ensemble can overfit as capacity grows; the aggressive run demonstrates
this directly. Future work should prioritize validation-based leaf refresh or
pruning, replay, and frozen pretrained representations rather than simply
adding more trees.
