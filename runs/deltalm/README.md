> **Migration note:** This is a copy of the original DeltaLM design and reproduction documentation. The implementation remains in the sibling DeltaLM checkout (`../../../DeltaLM`), while the unusual-model run artifacts live in this directory. The conventional `base_tinybrain` run was excluded and remains in DeltaLM. Historical `runs/...` commands work locally through compatibility symlinks.

# DeltaLM — a transformer shaped around a closed-form local learning rule

## The design constraint

If you're not allowed to backpropagate, then **every trainable matrix must sit in a position where you can write down its target directly**. That forces three architectural decisions:

1. **Every trainable matrix is the *last* linear map of some branch**, so its output target is a vector in the residual stream, and its input is an already-computed activation. Learning it is a *linear* least-squares problem — convex, solvable in closed form.
2. **Everything between two trainable matrices is either elementwise or a known linear operator**, so targets can be pushed backwards through it analytically (pseudo-inverse / derivative / adjoint) instead of by differentiation.
3. **Pure residual wiring with no parameters on the skip path**, so the identity map is an exact target-propagation channel all the way down to the embeddings.

The result is a transformer-like stack trained by **LT-RLS** (Local-Target Recursive Least Squares): a whitened delta rule with target-based credit assignment. No autograd, no learning-rate schedule, no Adam state, no backward graph.

---

## Architecture

```
h⁰ = E[ids]                                    # trainable embedding

for ℓ = 1..L:
    # ---- mixing sub-block ----
    u  = RMSNorm(h)
    q  = u R_q ,  k = u R_k                    # FIXED random buffers (+RoPE)
    v  = u R_v                                 # trainable
    m  = CausalMHA(q, k, v)                    # parameter-free operator
    h  = h + m W_o                             # trainable

    # ---- channel sub-block ----
    u  = RMSNorm(h)
    a  = u R_in                                # trainable  d → F
    f  = tanh(a) + λ_leak · a                  # leaky tanh: invertible, σ' ∈ [0.1, 1.1]
    h  = h + f W_out                           # trainable  F → d

z = RMSNorm(h^L) U                             # trainable head
```

Deliberate choices:

* **Leaky tanh, not GELU/SwiGLU.** Target propagation must divide by σ′. A leaky monotone activation bounds that division by 10. This is the single most important activation choice for a non-backprop network.
* **Fixed random Q/K.** Attention *scores* are a nonlinearity of two trainable maps; assigning them targets requires differentiating softmax. Instead the addressing hash is fixed and random, but it reads the *trained* residual stream, so matching quality improves as `E`, `R_v`, `W_out` improve. `R_v` and `W_o` carry all the trainable capacity of the mixer.
* **RMSNorm with no gain parameter.** Its inverse is a scalar per token, which we need in the target pass.
* **Untied embeddings.** `E` gets a one-hot least-squares rule, `U` gets a dense one; tying them would mix two incompatible sufficient statistics.

---

## The learning rule

For any trainable `W ∈ R^{n×m}` with per-token inputs `x`, current output `y = xW`, target `t`, and token weight `w`:

$$
\Delta W \;=\; \Big(\textstyle\sum_i w_i x_i x_i^\top + \lambda I\Big)^{-1} \sum_i w_i x_i (t_i - y_i)^\top
$$

This is the **exact minimiser of a ridge-regularised local least-squares problem**, computed by one Cholesky solve. It is the Widrow–Hoff delta rule `xᵀe` *whitened by the local input inverse-covariance* — i.e. recursive least squares / a damped Gauss–Newton step in a **local** objective.

Why this is not gradient descent:

* There is no global loss being differentiated. `∂L/∂W` is never formed for hidden layers.
* There is no chain rule through the network. Credit arrives as a **target vector**, produced by pseudo-inverses and adjoints, not by Jacobian products of derivatives.
* There is no learning rate. `λ` is a trust region, `η` is a damping factor on a Newton step.
* It's **stateless by default** (no momentum/variance buffers). Microbatching is *exact*: the rule is linear in sufficient statistics `S = XᵀWX`, `B = XᵀW E`, so you just add them.

The only derivative used anywhere is the softmax output error `p − y`, exactly as the classical delta rule uses `t − y`.

---

## Credit assignment (the target pass)

**Head.** Logit-space target `t_z = z + α(y_onehot − p)`. Push it back through the head with its *exact* minimum-norm pseudo-inverse (`UUᵀ` is only `d×d`), then undo RMSNorm:

$$e^L = \big(\delta z\, U^\top (UU^\top + \epsilon I)^{-1}\big)\cdot \mathrm{rms}(h^L)$$

**Each sub-block, top-down**, given error `e` on its output:

| step | operation |
|---|---|
| output matrix (`W_o` / `W_out`) | target correction = `β·e` (its input is `m` / `f`) |
| back through the output matrix | `δ = β·e · (WᵀW + εI)⁻¹ Wᵀ` — a `d×d` inverse, cheap |
| MLP: back through activation | `δa = δf / σ′(a)` (elementwise, bounded) |
| Attn: back through mixing | `δv_s = Σ_{t≥s} A[t,s]·δm_t / Σ_{t≥s} A[t,s]` — the **column-normalised adjoint** of the causal attention matrix, computed chunked |
| input matrix (`R_v` / `R_in`) | target correction = `δv` / `δa` (its input is `u`, only `d` wide) |
| skip path | `e` passes down **undamped** (identity is exact) |

**Embedding.** One-hot features ⇒ the information matrix is diagonal ⇒ the closed-form solution is a weighted mean:
`ΔE[v] = Σ_{i: id_i=v} w_i e⁰_i / (Σ w_i + prior)`.

`β` (branch gain) prevents every layer from trying to produce the whole correction; `η` (damping) absorbs the residual overshoot. Optional deep supervision (`aux_weight`) injects a fresh head-derived target at each block boundary — useful because it costs one extra head pass per layer and gives lower layers a non-decaying signal.

---

## Cost

Per update, roughly **2–4× forward FLOPs** (backprop is ~3×), no activation graph:

* dominant extra term: `XᵀX` for `W_out` (`N·F²`) and its Cholesky (`F³/3`)
* everything else is `d×d`
* memory: `2L+1` residual-stream snapshots (sub-block internals are *recomputed* in the target pass) + one `F×F` statistic per layer

---

## Usage

### Pretraining

```python
cfg = DeltaLMConfig(vocab_size=32000, d_model=512, n_layers=8, d_ff=2048)
model = DeltaLM(cfg).cuda()

for batch in loader:                                  # batch: (B, T) token ids
    upd = compute_update(model, batch)                # mask=None -> train on everything
    apply_update(model, upd)
    print(upd.info["loss"])
```

Exact microbatching (no approximation, unlike gradient averaging with nonlinear losses):

```python
acc = UpdateAccumulator(model)
for micro in chunks(batch, 4):
    compute_update(model, micro, accumulator=acc)
apply_update(model, acc.finish())
```

### Instruction tuning

```python
# tokens = [prompt ids ... , response ids ...]
mask = torch.zeros_like(tokens)
mask[:, prompt_len:] = 1          # only response tokens are targets
upd = compute_update(model, tokens, mask)
apply_update(model, upd)
```

Prompt tokens still participate in the forward pass and in attention; they just contribute zero weight to every least-squares problem.

### RL (GRPO-style group advantages)

```python
model.eval()
seqs, rewards = [], []
for prompt in prompts:
    group = [model.generate(prompt[None], max_new_tokens=64, temperature=1.0)[0]
             for _ in range(G)]
    seqs += group
    rewards += [reward_fn(s) for s in group]

tokens = pad_stack(seqs)                                   # (B, T)
mask   = completion_mask(tokens, prompt_lens)              # (B, T)
r      = torch.tensor(rewards).view(-1, G)
adv    = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)

upd = compute_update(model, tokens, mask, advantages=adv)   # signed weights
apply_update(model, upd)
```

Negative advantages flip the target direction (`−(y − p)`) with weight `|A|`, so the least-squares problem stays positive-definite — this is a reward-weighted delta rule rather than a variance-prone policy-gradient estimator. For a KL penalty, pass `ref_probs` (reference-policy probabilities on the completion positions) and `kl=0.02`; it enters as an extra logit-space target term.

---

## Smoke test

```python
if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V = 64
    cfg = DeltaLMConfig(vocab_size=V, d_model=128, n_layers=3, n_heads=4,
                        d_ff=512, max_seq_len=128, chunk=512)
    model = DeltaLM(cfg).to(dev)

    P = torch.rand(V, V) ** 3
    P /= P.sum(-1, keepdim=True)                # random bigram chain

    def sample(B, T):
        x = torch.randint(V, (B, 1))
        out = [x]
        for _ in range(T - 1):
            x = torch.multinomial(P[x[:, 0]], 1)
            out.append(x)
        return torch.cat(out, -1).to(dev)

    for step in range(301):
        upd = compute_update(model, sample(16, 64))
        apply_update(model, upd)
        if step % 25 == 0:
            print(f"{step:4d}  loss {upd.info['loss']:.4f}")
```

Loss should fall from `ln 64 ≈ 4.16` toward the bigram entropy (~2.5 nats) within a few dozen updates — with no learning rate anywhere.

---

## Honest limitations

* **This will not match a backprop transformer at scale.** Fixed random Q/K means attention patterns are never directly optimised, and identity-skip target propagation is a biased credit signal. Expect a real perplexity gap. The trade is: no backward graph, no optimizer state, closed-form steps, exact microbatching, and per-layer updates that are trivially parallel/pipelined since they depend only on local statistics.
* **The three knobs that matter** are `branch_gain` (β), `damping` (η), and `target_clip`. If loss diverges, lower `damping` to 0.1 and `branch_gain` to 0.25. If lower layers learn too slowly, set `aux_weight=0.3`. If you use small batches, set `curvature_decay=0.9`.
* **Cholesky cost** is `F³/3` per layer per step. For `d_ff ≥ 4096`, either group `W_out` into block-diagonal chunks (each with its own small solve) or refactor every *k* steps using the EMA preconditioner.
* **`pinv_ridge` is a safety rail**, not a cosmetic epsilon: it bounds how much the pseudo-inverses can amplify a target. Don't set it below `1e-3`.
* Generation here recomputes the whole prefix; add a KV cache before doing serious RL rollouts.

The architecture is deliberately the *dual* of the rule: change the rule and you must change where the linear maps sit. If you want to extend it, the natural next step is replacing the fixed Q/K hash with a pair of matrices trained by a **local reconstruction objective** (fit `R_q`, `R_k` so that attention reconstructs a neighbouring token's residual vector) — still closed-form, still no backprop, and it removes the main expressivity bottleneck.

## Adding the local reconstruction objective

The bottleneck in the previous version was that `R_q`, `R_k` were a fixed random hash. Here they become trainable, fit by **two extra closed-form local least-squares problems** — same LT-RLS machinery, same `d×d` solves, still no autograd.

## The objective

Work per head. Let `v_s = u_s R_v` be the value vector and define the **address code**

$$\hat a_s = v_s / \lVert v_s\rVert \qquad \text{(stop-gradient)}$$

Under a softmax-kernel view of attention, the retrieval distribution that best reconstructs the *next* state `v_{t+1}` from the observed values `{v_s}_{s≤t}` is

$$A^*[t,s] \;\propto\; \exp\big(\langle \hat a_{t+1}, \hat a_s\rangle / \tau\big)$$

So we want the learned scores to approximate `log A*`. That decomposes into two independent regressions, each linear in its parameters:

| map | input | reconstruction target | meaning |
|---|---|---|---|
| `R_q` | `u_t` | `â_{t+1}` | *"encode the content I am about to need"* |
| `R_k` | `u_s` | `â_s` | *"encode the content I hold"* |

$$\Delta R_q = \Big(\textstyle\sum_t w_t u_t u_t^\top + \lambda I\Big)^{-1}\textstyle\sum_t w_t u_t\big(\hat a_{t+1} - u_tR_q\big)^\top$$

and identically for `R_k` with target `â_s`. Both are `d×d` solves. Attention then uses **cosine scores** (`q`, `k` L2-normalised per head, logit scale `√D_h`), so the regression targets being unit-norm is exactly consistent with the operator.

Three properties worth noting:

* **Strictly causal at inference.** `â_{t+1}` appears only as a *training target* — it is the label. The query itself is computed from `u_t` alone.
* **No collapse pressure.** `R_v` is trained by the main target-propagation rule, not by this objective, so it has no incentive to make `â` trivially predictable. No EMA target network needed.
* **No targets flow into `R_q`/`R_k` from the error path.** Addressing is shaped purely by the local objective; the main credit-assignment pass is untouched.

An `induct` variant is included: keys read a structurally shifted input (`k_s` from `u_{s−1}`), queries reconstruct the *current* address. That turns the head into a guaranteed induction operator ("find where this content occurred before, return what followed") which bootstraps immediately instead of waiting for predecessor information to appear in the residual stream.

---

## Ablation smoke test

The copy task is the right probe: predicting the second half of `[r, r]` requires retrieving what followed a matching context, which is exactly what the reconstruction objective shapes.

```python
if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V, K = 64, 16

    def copy_batch(B):
        r = torch.randint(V, (B, K))
        return torch.cat([r, r], dim=1).to(dev)      # (B, 2K)

    for mode in ("fixed", "recon"):
        torch.manual_seed(0)
        cfg = DeltaLMConfig(vocab_size=V, d_model=128, n_layers=3, n_heads=4,
                            d_ff=512, max_seq_len=64, chunk=512,
                            address_mode=mode, address_objective="predict")
        model = DeltaLM(cfg).to(dev)
        mask = torch.zeros(8, 2 * K, device=dev); mask[:, K:] = 1   # score 2nd half
        for step in range(201):
            tok = copy_batch(8)
            m = torch.zeros_like(tok, dtype=torch.float32); m[:, K:] = 1
            upd = compute_update(model, tok, m)
            apply_update(model, upd)
            if step % 50 == 0:
                extra = f"  addr_mse {upd.info.get('addr_mse', float('nan')):.4f}" if mode == "recon" else ""
                print(f"{mode:6s} {step:4d}  loss {upd.info['loss']:.4f}{extra}")
```

`addr_mse` is the per-component reconstruction error of the two addressing regressions — it should fall steadily and is the direct diagnostic for whether addressing is learning. With `address_use_mask=False` (default) the addressing maps are fit on *all* positions, including the first half, which is what lets keys in the retrieved region become meaningful.

## New knobs

| knob | default | note |
|---|---|---|
| `address_mode` | `"recon"` | set `"fixed"` to reproduce the previous behaviour |
| `address_objective` | `"predict"` | `"induct"` uses structurally shifted keys — try this on copy/retrieval-heavy data |
| `address_damping` | `0.5` | the target `â` moves as `R_v` learns, so damp below 1 |
| `addr_sharpness` | `1.0` | logits are `√D_h · cos(q,k)`. Lower to ~0.5 if attention collapses onto the diagonal early |
| `address_use_mask` | `False` | the auxiliary objective is on representations, not labels, so running it on prompt tokens is normally safe and helps SFT/RL. Set `True` if you want strict mask semantics |

Cost added: two `d×d` Cholesky solves and two `N·d²` Gram products per layer — a few percent of the existing update. Everything else (target propagation, microbatch exactness, RL advantage handling, KL-to-reference) is unchanged.

Honest expectation: this removes the specific bottleneck I flagged, and should help most on in-context retrieval and copy behaviour. It does not close the gap to backprop overall — the identity-skip credit signal is still biased, and `R_v`/`W_o` still receive no direct gradient about *where* to attend.

## TinyBrain cached-data small run

A reproducible, offline smoke workflow is provided for the cached
`exnivo/tinybrain-base` JSONL dataset:

```bash
# Uses the pytorch314 conda interpreter and basalt-gpu for the GPU job.
scripts/run_tinybrain_small.sh

# CPU regression tests
/run/media/qq/Ext2TB/Storage/miniconda/envs/pytorch314/bin/python \
  -m unittest discover -s tests -v
```

The wrapper prepares a bounded token slice, trains for 200 updates, evaluates
validation loss, saves a checkpoint, and generates a few samples. See
[the TinyBrain findings](docs/TINYBRAIN_FINDINGS.md) for the measured results,
the head-update bug fix, artifact locations, resume instructions, and limitations.

For CPU-only smoke tests that do not invoke Basalt and explicitly hide the GPU
from PyTorch:

```bash
DEVICE=cpu SKIP_SAMPLES=1 scripts/run_tinybrain_small.sh
```

CPU mode uses a separate default output directory, `runs/tinybrain_small/cpu_run`.
See the findings document for measured CPU throughput and the GPU comparison.
## Larger TinyBrain GPU run

For the larger, time-limited pretraining experiment (18.77M parameters and a
32M-token random slice), run:

```bash
# Regenerate the random slice and train for about 9.5 minutes on GPU.
scripts/run_tinybrain_proper.sh

# Reuse the existing prepared slice.
SKIP_PREPARE=1 scripts/run_tinybrain_proper.sh
```

The proper-run wrapper uses `basalt-gpu`, stops cleanly at the configured time
limit, and verifies the final checkpoint. It also saves a best-validation
checkpoint. See [the findings](docs/TINYBRAIN_FINDINGS.md) for the divergence
fix, measured losses, throughput, and artifact paths.

Experiment outputs live under the git-ignored `runs/` directory.
