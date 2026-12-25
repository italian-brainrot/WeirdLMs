> **Implementation location:** The reusable ARC-LM implementation now lives in
> `../../src/arc_lm/`; run artifacts live in this directory. Install the
> WeirdLMs package with `python -m pip install -e .`, or use `PYTHONPATH=src`
> from the repository root. Historical `outputs/...` paths below refer to the
> original ARC-LM checkout; use `runs/arc-lm/...` for the migrated artifacts.
> See [the update audit](docs/UPDATE_AUDIT.md) for batch-level gradient checks.

# ARC‑LM: an Attractor Recurrent Cortex trained by Contrastive Trace Learning

**One-line summary:** the model is a *deep symmetric attractor network* sitting on top of *fixed-pole complex traces* of the token stream. Learning is not error regression — it is **the difference of two fixed points**: a free-running phase and a phase nudged by the observed (or rewarded) token. The local updates are `post ⊗ pre` measured in two phases; an optional adaptive optimizer normalizes those same local deltas without constructing an autograd graph. No backprop, no matrix inverses, no whitening, no per-layer targets.

## TinyBrain pretraining workflow

An offline, resumable training pipeline and a measured 50,000-step batch-8
experiment are included. See [the reproduction guide](docs/TRAINING.md) and
[measured findings](docs/FINDINGS.md). The canonical local checkpoint is
`runs/arc-lm/tinybrain-pretrained/final.pt` (with `latest.pt` containing the Adam
and data-stream state for further training). Checkpoints are intentionally
ignored by Git; text metrics and summaries are versioned.

```bash
conda run -n pytorch314 python -m pytest -q
conda run -n pytorch314 python -m arc_lm.train --steps 20 --device cpu
```

---

## Why this is a different point in design space

| | Your candidate (Transformer + Local-Target RLS) | **ARC-LM + Contrastive Trace Learning** |
|---|---|---|
| Credit assignment | Explicit **targets** synthesized per layer | **Physical relaxation**: the network's own fixed point shifts when the output is nudged |
| Core math | Recursive least squares / whitened delta | **Difference of correlations** at two fixed points (contrastive Hebbian) |
| Linear algebra | Covariance + inverse / whitening per module | None. Only matmuls and outer products |
| Error signal | Regression residual against a target | A **nudge vector** injected at the top layer only; hidden layers never see a target |
| Temporal credit | Attention context / BPTT-free targets | **Exact adjoint of a fixed linear trace** = the same leaky scan run backwards |
| Architecture | Attention stack, norms, MLPs | Symmetric-weight attractor ladder, **no normalization inside the recurrence**, tanh units, contraction-constrained weights |
| RL signal | Reward-weighted target | **Signed nudge** (β·advantage). Negative advantage ⇒ automatic anti-Hebbian |
| Backward pass | none (local) | none (local) |

The only place a prediction error appears is the **linear readout** (`onehot − p`), which is unavoidable for any softmax LM. Nothing is propagated from it as a target; it only *nudges the top layer's activity*, and the network does the rest.

---

## Architecture (each choice is forced by the learning rule)

Let `d` = width, `L` = attractor depth, `G` = number of trace poles.

### Fixed-pole complex traces (temporal front-end, **zero learned recurrence**)

Token embedding `e_t = E[x_t]`. For each pole `λ_g = ρ_g e^{iθ_g}` (fixed, never learned):

```
m^g_t = λ_g · m^g_{t-1} + s_g · e_t ,      s_g = sqrt(1 - ρ_g²)   (unit stationary variance)
c_t   = concat_g [ Re m^g_t , Im m^g_t ]   ∈ R^{2Gd}
```

Damped oscillators, not just EMAs — this gives a rich convolutional basis (S4/LRU-like) instead of a recency-weighted bag of words. The default six-pole basis can be replaced with `--pole-set rich`, which adds π/2 and π frequencies for short-lag and sign-changing features. **Because the recurrence is fixed and diagonal, its adjoint is the same scan run backwards with `conj(λ)`.** That is the entire temporal credit assignment: one add per state per step, no Jacobians, no BPTT.

### Drive

```
z_t = tanh(Q c_t)                       # clamped input to the cortex, never relaxed
u^ℓ_t = P_ℓ z_t + b_ℓ    for ℓ = 1..L-1  # skip-drive into every layer above the first
```

### Symmetric attractor ladder (the part that learns by relaxation)

States `h^ℓ_t`, `a^0 = z_t`, `a^ℓ = h^{ℓ-1}`. Energy:

```
E(h) = Σ_ℓ [ G(h^ℓ) − (h^ℓ)ᵀ W_ℓ a^ℓ − (h^ℓ)ᵀ u^ℓ ] ,   G' = tanh⁻¹
```

Gauss–Seidel relaxation, alternating up/down sweeps, damped:

```
pre^ℓ = W_ℓ a^ℓ  +  W_{ℓ+1}ᵀ h^{ℓ+1}  +  u^ℓ  [+ nudge if ℓ = L-1]
h^ℓ  ← (1-α) h^ℓ + α tanh(pre^ℓ)
```

Design constraints imposed **by the rule**:
* **Tied symmetric feedback** (`W_{ℓ+1}ᵀ`) ⇒ a real energy exists ⇒ the contrastive difference is a valid credit signal.
* **No LayerNorm/RMSNorm inside the attractor** — normalization breaks the symmetry that makes the rule correct. Stability comes from damping and a fast power-iteration **spectral-norm cap** on `W_ℓ` enforced after every update. The cap is approximate (power-iteration and floating-point error), so `fp_residual` is the practical fixed-point convergence diagnostic; exact SVD projection was tested but was about 2× slower without a measured accuracy gain.
* **Positions are independent given `c_t`** ⇒ relaxation is *fully parallel over the sequence*. There is no sequential-in-time nonlinear recurrence anywhere.
* Readout is a **pure tap**, never fed back: `logits = logit_scale · h^{L-1} Oᵀ + output_bias`. The optional bias is outside the attractor and provides a learned byte/unigram prior; it does not change the symmetric energy.

---

## The learning rule

### Spatial credit: nudged contrastive Hebbian

Per target position `t` with weight `w_t` (mask × advantage):

1. **Free phase** → fixed point `h⁰`, prediction `p_t = softmax(h^{L-1} Oᵀ)`.
2. **Nudge** the top layer by `β w_t · ∂log p(y_t)/∂h^{L-1} = β w_t (O[y_t] − p_t O)`.
3. **Nudged phase** → fixed points `h^{+β}`, `h^{−β}` (central difference; warm-started from `h⁰`).

With `denom = 2β` (or `β` for one-sided), the updates are pure correlation differences:

```
ΔW_ℓ = (1/denom) Σ_t [ h^{+,ℓ} ⊗ a^{+,ℓ}  −  h^{−,ℓ} ⊗ a^{−,ℓ} ]
ΔP_ℓ = (1/denom) Σ_t (h^{+,ℓ} − h^{−,ℓ}) ⊗ z_t
Δb_ℓ = (1/denom) Σ_t (h^{+,ℓ} − h^{−,ℓ})
ΔO   = Σ_t w_t (onehot(y_t) − p_t) ⊗ h^{0,L-1}_t          ← exact, local readout
Δoutput_bias = Σ_t w_t (onehot(y_t) − p_t)                  ← exact, when enabled
```

Every one of these needs **only the two endpoints of the synapse, in two phases**. Sign convention: these are *descent directions*, apply `θ ← θ + lr·Δ`. `apply_adam_update` optionally maintains first/second moments directly from these local descent directions and caps the actual step; it does not call autograd. A separate `w_trust` can be tighter for `W` than for the front-end/readout.

### Getting the signal from the attractor to the front-end (still no backprop)

Define the local **contrastive displacement** `g^ℓ_t = (h^{+,ℓ}_t − h^{−,ℓ}_t)/denom`. This *is* the sensitivity of the objective to that layer's drive, obtained without differentiating anything:

```
δ^z = W_0ᵀ g^0 + Σ_{ℓ≥1} P_ℓᵀ g^ℓ
δ^c = Qᵀ ( δ^z ⊙ (1 − z²) )
ΔQ  = Σ_t (δ^z ⊙ (1 − z²)) ⊗ c_t
```

### Temporal credit: exact trace adjoint

Split `δ^c` into per-pole real/imag parts `δ^g_t`. Then

```
a^g_k = conj(λ_g) a^g_{k+1} + s_g δ^g_k        (reverse scan, zero terminal state)
ΔE[x_k] += Σ_g Re a^g_k
```

That's it. **The backward-in-time operation is a scalar-decay accumulation** — the exact adjoint of a fixed diagonal linear system. No weight transposes chained through time, no stored graph.

> **Honesty note.** In the limit β→0 with converged relaxation, this rule *coincides* with the likelihood gradient — that's a correctness guarantee, not a mechanism. Mechanically it never differentiates: it runs the network twice and subtracts correlations. At finite β it optimizes a slightly different (implicitly regularized) objective. Masked positions get `w=0` ⇒ zero nudge ⇒ the two phases are *identical* ⇒ they contribute exactly zero to every update, automatically.

### Cost

Per token: `(free_sweeps + 2·nudge_sweeps) × (2L−1)` matmuls of `d×d`, plus the trace scans. With `L=4, 8+2·6=20` sweeps ≈ 140 `d²` flops/token — comparable to a 12-layer transformer's fwd+bwd (~430 `d²`), with **no activation graph**: you store `h⁰` (`L·d` per token) and `c` (`2G·d`). All updates are batched outer products (single matmuls).

---

## Using it for all three regimes

```python
# ---- Pretraining: every token is a target ----
upd = compute_update(model, tokens)                 # mask=None -> all ones
apply_update(model, upd, lr=1.0, trust=0.05)

# ---- Instruction tuning: mask = 1 only on response tokens ----
# prompt tokens still act as *context* (they drive the traces) but produce zero nudge.
mask = response_mask                                # (B,T) 0/1
upd = compute_update(model, tokens, mask=mask)
apply_update(model, upd, lr=1.0, trust=0.02)

# ---- RL (GRPO-style group advantages) ----
comp, logp = generate(model, prompt, n_new=128, temperature=1.0, top_k=50)
tokens = torch.cat([prompt, comp], dim=1)
adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)      # (B,) or token-aligned
mask = torch.zeros_like(tokens); mask[:, prompt.shape[1]:] = 1
weights = adv.float()  # signed; (B,) broadcasts, or use an aligned (B,T)
upd = compute_update(model, tokens, mask=mask, weights=weights)
apply_update(model, upd, lr=1.0, trust=0.01)
```

**Why RL falls out for free:** the nudge is `β·w·(O[y] − pO)`. A negative advantage flips the nudge, the nudged fixed point moves the *other* way, and every correlation difference flips sign — Hebbian becomes anti-Hebbian, automatically, in every layer. No log-prob ratio, no importance weights, no policy-gradient machinery. Clip `|w|` (config `weight_clip`) so `β|w|` stays in the linear-response regime.

You can add a KL anchor by passing an extra nudge term `−κ (p_ref − p) O` — it composes additively with the reward nudge because the rule is linear in the nudge.

---

## Measured TinyBrain result

The canonical checkpoint is a 50,000-step, batch-8 rich-pole run with 102,000,000
target tokens and 1,902,081 parameters. On 256 fixed held-out batches (261,120
target tokens), its mean byte NLL is **1.65782** (median 1.61634); the first 64
batches, used for the earlier model comparisons, give **1.58355**, versus
**1.83475** for the historical 20,000-step baseline. All model and Adam-moment
tensors are finite, and the checkpoint resumes exactly. These are research
results, not a claim of production language-model quality: greedy generation
still repeats phrases, and the fixed front-end lacks content-based retrieval.
See [FINDINGS.md](docs/FINDINGS.md) for the full ablation table and limitations.

## Practical guidance

**Hyperparameters that matter, in order**
1. `gain` (0.5–0.8) and `damping` (0.4–0.6) — control contraction. Watch `fp_residual`; it should fall to `<1e-3` within `free_sweeps`. If it plateaus high, lower `gain` or raise `free_sweeps`.
2. `beta` (0.1–0.4) — too big ⇒ biased credit; too small ⇒ float32 cancellation in the correlation difference. Sweep it and check that `update_ratio` is stable across a 4× range of β.
3. `two_sided=True` costs one extra relaxation but removes the O(β) bias. Worth it.
4. `trust` — relative-norm trust region per tensor for the legacy SGD helper. For adaptive training use `--optimizer adam --adam-lr 0.001 --trust 0.01 --w-trust 0.0005` as a starting point, then decay `adam_lr`; the adaptive helper caps the actual step, while the legacy helper retains its historical delta-space cap.

**Diagnostics to log**: `fp_residual`, `nudge_rms` (should be ~1e-2–1e-1, not ~0), per-tensor `‖Δ‖/‖θ‖`, and the *sign stability* of `ΔW` across mini-batches (if it flips randomly, β is too small or the attractor isn't converging).

**Known limitations, stated plainly**
* The front-end is a *fixed* linear basis: no content-based retrieval, so in-context copying / induction heads are weaker than attention. More poles helped modestly; wider `d` and an all-layer direct drive did not show a material gain in the measured probes. A content-based associative-recall block remains the most promising next architecture change.
* Long training can drive some `W` layers toward low-rank solutions even with the spectral cap. This did not prevent the measured NLL improvement, but it weakens the intended deep-attractor interpretation; spectral/orthogonal regularization or a fixed-feedback ablation is a useful next experiment.
* Weight symmetry (transpose feedback) is required for the energy argument. A drop-in variant uses fixed random feedback matrices `B_ℓ` instead of `W_ℓᵀ`; contrastive Hebbian is empirically tolerant of this, at some accuracy cost — worth an ablation.
* Cost is ~2–3× a forward pass, but with **no activation graph and no backward lock**: layers can be updated as soon as their two phases are available.
* This is a research design, not a validated LLM recipe. Validate in this order: (a) overfit one batch (the `__main__` test), (b) char-level text8 / small corpus vs. a parameter-matched transformer, (c) sweep β and sweeps, (d) only then scale.

**Natural extensions**: selective (input-gated) traces — the adjoint stays a scan with time-varying coefficients; a stack of attractor blocks with separate nudges; using the free-phase energy as an intrinsic confidence/value signal for RL.