# arc_lm.py  —  Attractor Recurrent Cortex + Contrastive Trace Learning
# No autograd anywhere. Every tensor op runs under torch.no_grad().

import math
from dataclasses import dataclass

import torch
from torch import nn

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DEFAULT_POLES = (
    (0.000, 0.00), (0.700, 0.00), (0.900, 0.00),
    (0.900, 0.60), (0.980, 0.00), (0.995, 0.20),
)
# Additional high-frequency poles provide short-lag and sign-changing features.
RICH_POLES = DEFAULT_POLES + (
    (0.700, math.pi), (0.900, math.pi / 2),
    (0.900, math.pi), (0.980, math.pi / 2),
)


@dataclass
class CortexConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 4                       # attractor depth L (>=2)
    # fixed poles (rho, theta): lambda = rho * exp(i*theta). Never learned.
    poles: tuple[tuple[float, float], ...] = DEFAULT_POLES
    gain: float = 0.60                      # spectral cap on each W_l  -> contraction
    damping: float = 0.60                   # relaxation damping alpha
    free_sweeps: int = 32                   # converged free fixed point by default
    nudge_sweeps: int = 16                  # warm-started from the free fixed point
    gen_sweeps: int = 4                     # retained for config compatibility; generation matches forward
    beta: float = 0.20                      # nudge strength
    two_sided: bool = True                  # central difference (lower bias)
    weight_clip: float = 3.0                # clip |advantage| so beta*|w| stays small
    chunk: int = 32                         # trace scan chunk length
    logit_scale: float = 1.0
    # Optional readout-only byte/unigram prior.  It is outside the attractor,
    # so it does not affect the symmetric energy or its contrastive rule.
    output_bias: bool = False


# --------------------------------------------------------------------------- #
# Fixed-pole linear scan (chunked, exact, parallel over time)
#   y_t = lam * y_{t-1} + scale * x_t     with zero initial state
# K, v already contain `scale`. For the adjoint pass use conj(K), conj(v).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _scan(x: torch.Tensor, K: torch.Tensor, v: torch.Tensor,
          reverse: bool = False) -> torch.Tensor:
    """x: (B,T,G,D) complex ; K: (C,C,G) complex ; v: (C,G) complex -> (B,T,G,D)."""
    if reverse:
        x = x.flip(1)
    B, T, G, D = x.shape
    C = K.shape[0]
    y = torch.empty_like(x)
    state = torch.zeros(B, 1, G, D, dtype=x.dtype, device=x.device)
    for s in range(0, T, C):
        n = min(C, T - s)
        yc = torch.einsum('ijg,bjgd->bigd', K[:n, :n], x[:, s:s + n])
        yc = yc + v[:n][None, :, :, None] * state
        y[:, s:s + n] = yc
        state = yc[:, -1:]
    return y.flip(1) if reverse else y


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CortexLM(nn.Module):
    def __init__(self, cfg: CortexConfig):
        super().__init__()
        assert cfg.n_layers >= 2
        self.cfg = cfg
        d, L, V = cfg.d_model, cfg.n_layers, cfg.vocab_size
        G = len(cfg.poles); self.G = G

        # ---- learned parameters (all updated by the contrastive rule) ----
        self.E = nn.Parameter(torch.randn(V, d))                              # input emb
        self.O = nn.Parameter(torch.randn(V, d) / math.sqrt(d))               # readout
        self.Q = nn.Parameter(torch.randn(d, 2 * G * d) / math.sqrt(2 * G * d))
        self.P = nn.Parameter(torch.randn((L - 1) * d, d) / math.sqrt(d))     # skip drive
        self.b = nn.Parameter(torch.zeros(L - 1, d))
        self.W = nn.Parameter(torch.randn(L, d, d) / math.sqrt(d))            # symmetric
        self.register_parameter(
            'output_bias',
            nn.Parameter(torch.zeros(V)) if cfg.output_bias else None,
        )

        # ---- fixed trace dynamics ----
        rho = torch.tensor([p[0] for p in cfg.poles], dtype=torch.float32)
        th  = torch.tensor([p[1] for p in cfg.poles], dtype=torch.float32)
        s   = torch.sqrt((1 - rho ** 2).clamp(min=1e-6))
        self.register_buffer('lam', torch.polar(rho, th))                     # (G,)
        self.register_buffer('trace_scale', s)                                # (G,)

        C = cfg.chunk
        k = torch.arange(C + 1, dtype=torch.float32)
        pows = torch.polar(rho[None, :] ** k[:, None], th[None, :] * k[:, None])  # (C+1,G)
        i = torch.arange(C)
        diff = i[:, None] - i[None, :]
        Kf = pows[diff.clamp(min=0)] * (diff >= 0)[:, :, None] * s[None, None, :]
        vf = pows[1:C + 1]
        self.register_buffer('Kf', Kf.contiguous())
        self.register_buffer('vf', vf.contiguous())
        self.register_buffer('Kb', Kf.conj().contiguous())
        self.register_buffer('vb', vf.conj().contiguous())

        self.project_()

    # ---- cap the spectral norm of every W_l ----
    # Power iteration is intentionally inexpensive; it is an approximation,
    # so fp_residual (not this estimate alone) is the convergence diagnostic.
    @torch.no_grad()
    def project_(self, iters: int = 15):
        d, g = self.cfg.d_model, self.cfg.gain
        for l in range(self.cfg.n_layers):
            Wl = self.W[l]
            v = torch.randn(d, device=Wl.device, dtype=Wl.dtype)
            v = v / (v.norm() + 1e-8)
            for _ in range(iters):
                u = Wl @ v;      u = u / (u.norm() + 1e-8)
                v = Wl.t() @ u;  v = v / (v.norm() + 1e-8)
            sn = (Wl @ v).norm()
            if sn > g:
                Wl.mul_(g / (sn + 1e-8))

    # ---- front end ----
    @torch.no_grad()
    def encode(self, tokens: torch.Tensor):
        B, T = tokens.shape
        d, G = self.cfg.d_model, self.G
        e = self.E[tokens]                                              # (B,T,d)
        x = e.unsqueeze(2).expand(B, T, G, d).to(torch.complex64)
        m = _scan(x, self.Kf, self.vf)                                  # (B,T,G,d)
        c = torch.stack([m.real, m.imag], dim=3).reshape(B, T, 2 * G * d)
        z = torch.tanh(c @ self.Q.t())                                  # (B,T,d)
        return c, z

    @torch.no_grad()
    def drive(self, z: torch.Tensor):
        B, T, d = z.shape
        L = self.cfg.n_layers
        return (z @ self.P.t() + self.b.reshape(-1)).view(B, T, L - 1, d)

    # ---- relaxation: alternating bottom-up / top-down Gauss-Seidel sweeps ----
    @torch.no_grad()
    def relax(self, z, u, nudge, h_init, sweeps):
        B, T, d = z.shape
        L, a = self.cfg.n_layers, self.cfg.damping
        W = self.W
        h = torch.zeros(B, T, L, d, device=z.device, dtype=z.dtype) \
            if h_init is None else h_init.clone()
        for it in range(sweeps):
            order = range(L) if it % 2 == 0 else range(L - 1, -1, -1)
            for l in order:
                pre = torch.matmul(z if l == 0 else h[:, :, l - 1], W[l].t())
                if l < L - 1:
                    pre = pre + torch.matmul(h[:, :, l + 1], W[l + 1])   # W^T feedback
                # P/b drive layers 1..L-1 (not layer 0).  Keeping this
                # indexing consistent with drive() is essential for the
                # contrastive P/b updates below.
                if l > 0:
                    pre = pre + u[:, :, l - 1]
                if l == L - 1 and nudge is not None:
                    pre = pre + nudge
                h[:, :, l] = (1 - a) * h[:, :, l] + a * torch.tanh(pre)
        return h

    @torch.no_grad()
    def readout(self, h_top: torch.Tensor) -> torch.Tensor:
        """Final logits; the optional bias is in final-logit units."""
        logits = (h_top @ self.O.t()) * self.cfg.logit_scale
        if self.output_bias is not None:
            logits = logits + self.output_bias
        return logits

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor):
        """logits for predicting tokens[:,1:] from tokens[:,:-1]."""
        _, z = self.encode(tokens[:, :-1])
        u = self.drive(z)
        h = self.relax(z, u, None, None, self.cfg.free_sweeps)
        return self.readout(h[:, :, -1])


# --------------------------------------------------------------------------- #
# The update object
# --------------------------------------------------------------------------- #
@dataclass
class Update:
    deltas: dict[str, torch.Tensor]   # descent directions, keyed by parameter name
    stats: dict[str, float]
    n_train: float


def _align(x: torch.Tensor | None, T: int, batch_size: int | None = None):
    """Align a mask/weight tensor with the ``T-1`` target positions.

    In addition to ``(B,T)`` and ``(B,T-1)``, a one-dimensional ``(B,)``
    tensor is a per-sequence value and is broadcast over all targets.  A
    ``(B,1)`` tensor has the same meaning.  This keeps the RL API's documented
    per-sequence advantages usable without a manual expand step.
    """
    if x is None:
        return None
    if x.ndim == 1:
        if batch_size is not None and x.shape[0] != batch_size:
            raise ValueError(f"expected batch size {batch_size} per-sequence values, got {x.shape[0]}")
        return x.unsqueeze(1)
    if x.ndim != 2:
        raise ValueError("mask/weights must be (B,), (B,1), (B,T), or (B,T-1)")
    if batch_size is not None and x.shape[0] != batch_size:
        raise ValueError(f"expected batch size {batch_size}, got {x.shape[0]}")
    if x.shape[1] == T:
        return x[:, 1:]
    if x.shape[1] in (T - 1, 1):
        return x
    raise ValueError(
        f"mask/weights target dimension must be {T}, {T - 1}, or 1; got {x.shape[1]}"
    )


# --------------------------------------------------------------------------- #
# THE function: tokens + mask (+ optional per-token weights) -> parameter update
# --------------------------------------------------------------------------- #
@torch.no_grad()
def compute_update(model: CortexLM,
                   tokens: torch.Tensor,                 # (B,T) long
                   mask: torch.Tensor | None = None,  # (B,T) 1 = train on this token
                   weights: torch.Tensor | None = None,  # (B,T) signed advantage (RL)
                   targets: torch.Tensor | None = None,  # (B,T-1) override targets
                   normalize: bool = True,
                   stats: bool = True) -> Update:
    cfg = model.cfg
    B, T = tokens.shape
    assert T >= 2
    inp = tokens[:, :-1]
    tgt = tokens[:, 1:] if targets is None else targets

    w = torch.ones(B, T - 1, device=tokens.device, dtype=torch.float32)
    m_ = _align(mask, T, B)
    if m_ is not None:
        w = w * m_.to(device=tokens.device, dtype=torch.float32)
    w_ = _align(weights, T, B)
    if w_ is not None:
        w = w * w_.to(device=tokens.device, dtype=torch.float32)
    w = w.clamp(-cfg.weight_clip, cfg.weight_clip)
    n_train = w.abs().sum().clamp(min=1.0)

    if tgt.shape != (B, T - 1):
        raise ValueError(f"targets must have shape {(B, T - 1)}, got {tuple(tgt.shape)}")

    d, L, G, V = cfg.d_model, cfg.n_layers, model.G, cfg.vocab_size
    N = B * (T - 1)

    # ---------------- phase 1: free-running ----------------
    c, z = model.encode(inp)
    u = model.drive(z)
    h0 = model.relax(z, u, None, None, cfg.free_sweeps)
    htop = h0[:, :, -1]
    logits = model.readout(htop)
    p = torch.softmax(logits, dim=-1)

    # ---------------- nudge: only the top layer, only where w != 0 ----------------
    nd = cfg.logit_scale * (model.O[tgt] - p @ model.O) * w.unsqueeze(-1)  # d log p(y) / d h_top
    hp = model.relax(z, u,  cfg.beta * nd, h0, cfg.nudge_sweeps)
    if cfg.two_sided:
        hm = model.relax(z, u, -cfg.beta * nd, h0, cfg.nudge_sweeps)
        denom = 2.0 * cfg.beta
    else:
        hm, denom = h0, cfg.beta

    # ---------------- contrastive correlation differences ----------------
    zf = z.reshape(N, d)
    dW = torch.zeros_like(model.W)
    g = (hp - hm) / denom                                     # (B,T,L,d)

    for l in range(L):
        aA = z if l == 0 else hp[:, :, l - 1]
        aB = z if l == 0 else hm[:, :, l - 1]
        HA = hp[:, :, l].reshape(N, d)
        HB = hm[:, :, l].reshape(N, d)
        dW[l] = (HA.t() @ aA.reshape(N, d) - HB.t() @ aB.reshape(N, d)) / denom

    dP = torch.zeros_like(model.P)
    db = torch.zeros_like(model.b)
    for l in range(1, L):
        gl = g[:, :, l].reshape(N, d)
        dP[(l - 1) * d:l * d] = gl.t() @ zf
        db[l - 1] = gl.sum(0)

    # ---------------- readout: exact local softmax delta ----------------
    H = htop.reshape(N, d)
    wf = w.reshape(N)
    dO = -cfg.logit_scale * ((p.reshape(N, V) * wf[:, None]).t() @ H)
    dO.index_add_(0, tgt.reshape(-1), cfg.logit_scale * H * wf[:, None])
    dlogit_bias = None
    if model.output_bias is not None:
        # The bias is added after logit_scale, hence no scale factor here.
        dlogit_bias = -(p.reshape(N, V) * wf[:, None]).sum(0)
        dlogit_bias.index_add_(0, tgt.reshape(-1), wf)

    # ---------------- drive MLP: contrastive signal x local gain ----------------
    gz = g[:, :, 0] @ model.W[0]
    for l in range(1, L):
        gz = gz + g[:, :, l] @ model.P[(l - 1) * d:l * d]
    xz = gz * (1.0 - z ** 2)
    dQ = xz.reshape(N, d).t() @ c.reshape(N, 2 * G * d)
    dc = (xz @ model.Q).view(B, T - 1, G, 2, d)

    # ---------------- temporal credit: exact adjoint of the fixed traces ----------------
    delta = torch.complex(dc[..., 0, :], dc[..., 1, :])        # (B,T-1,G,d)
    a = _scan(delta, model.Kb, model.vb, reverse=True)
    r = a.real.sum(dim=2)                                     # (B,T-1,d)
    dE = torch.zeros_like(model.E)
    dE.index_add_(0, inp.reshape(-1), r.reshape(N, d))

    deltas = {'W': dW, 'P': dP, 'b': db, 'Q': dQ, 'E': dE, 'O': dO}
    if dlogit_bias is not None:
        deltas['output_bias'] = dlogit_bias
    if normalize:
        for value in deltas.values():
            value.div_(n_train)

    st = {}
    if stats:
        lp = torch.log_softmax(logits, dim=-1)
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        st['nll'] = float(nll.mean())
        st['weighted_nll'] = float((nll * w).sum() / n_train)
        st['n_train'] = float(n_train)
        st['nudge_rms'] = float(g.pow(2).mean().sqrt())
        hchk = model.relax(z, u, None, h0, 1)                 # convergence diagnostic
        st['fp_residual'] = float((hchk - h0).abs().max())
        st['update_ratio'] = float(sum(v.norm() for v in deltas.values()) /
                                   sum(pp.norm() for pp in model.parameters()))
    return Update(deltas=deltas, stats=st, n_train=float(n_train))


# --------------------------------------------------------------------------- #
# Applying an update (relative-norm trust region keeps every layer sane)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def apply_update(model: CortexLM, upd: Update, lr: float = 1.0,
                 group_lr: dict[str, float] | None = None,
                 trust: float | None = 0.05, decay: float = 0.0,
                 project: bool = True):
    params = dict(model.named_parameters())
    for name, delta in upd.deltas.items():
        p = params[name]
        step = delta
        if trust is not None:
            pn, dn = p.norm(), step.norm()
            # A relative cap based only on ||p|| is zero for zero-initialized
            # parameters (notably b), which would make their updates permanently
            # impossible.  Use an absolute floor for that case; for ordinary
            # non-zero tensors this remains the usual relative trust region.
            cap = trust * max(float(pn), 1.0)
            if float(dn) > cap:
                step = step * (cap / (float(dn) + 1e-12))
        if decay:
            p.mul_(1.0 - lr * decay)
        p.add_(step, alpha=lr * (group_lr or {}).get(name, 1.0))
    if project:
        model.project_()


@torch.no_grad()
def apply_adam_update(model: CortexLM, upd: Update, state: dict,
                      lr: float = 1e-3, trust: float | None = 0.01,
                      group_trust: dict[str, float | None] | None = None,
                      decay: float = 0.0, betas: tuple[float, float] = (0.9, 0.999),
                      eps: float = 1e-8, project: bool = True):
    """Apply adaptive normalization to contrastive descent directions.

    ``upd.deltas`` are descent directions, not autograd gradients.  Adam's
    first/second moments are therefore updated directly from those local
    correlations; no backward graph is constructed.  Here ``trust`` caps the
    *actual* step (including ``lr``); the legacy SGD helper retains its
    historical delta-space cap for checkpoint compatibility.  A per-tensor
    ``group_trust`` can protect the attractor weights while allowing faster
    readout/front-end adaptation.  The state dictionary is deliberately plain
    Python/tensors so it can be saved with the model and data stream.
    """
    beta1, beta2 = betas
    state.setdefault('step', 0)
    state['step'] = int(state['step']) + 1
    step = int(state['step'])
    first = state.setdefault('first_moment', {})
    second = state.setdefault('second_moment', {})
    params = dict(model.named_parameters())
    group_trust = group_trust or {}
    for name, delta in upd.deltas.items():
        p = params[name]
        if name not in first:
            first[name] = torch.zeros_like(p)
            second[name] = torch.zeros_like(p)
        m, v = first[name], second[name]
        m.mul_(beta1).add_(delta, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(delta, delta, value=1.0 - beta2)
        mhat = m / (1.0 - beta1 ** step)
        vhat = v / (1.0 - beta2 ** step)
        actual_step = (mhat / (vhat.sqrt() + eps)) * lr
        if decay:
            p.mul_(1.0 - lr * decay)
        cap_trust = group_trust.get(name, trust)
        if cap_trust is not None:
            cap = cap_trust * max(float(p.norm()), 1.0)
            step_norm = float(actual_step.norm())
            if step_norm > cap:
                actual_step = actual_step * (cap / (step_norm + 1e-12))
        p.add_(actual_step)
    if project:
        model.project_()


# --------------------------------------------------------------------------- #
# Sampling (for RL rollouts) — same per-position relaxation as the forward pass
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate(model: CortexLM, prompt: torch.Tensor, n_new: int,
             temperature: float = 1.0, top_k: int | None = None):
    cfg = model.cfg
    B, T0 = prompt.shape
    d, G = cfg.d_model, model.G
    if n_new < 0:
        raise ValueError("n_new must be non-negative")
    if n_new == 0:
        return prompt.new_empty((B, 0)), prompt.new_empty((B, 0), dtype=torch.float32)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None")
    if top_k is not None:
        top_k = min(top_k, cfg.vocab_size)

    m = torch.zeros(B, G, d, dtype=torch.complex64, device=prompt.device)
    out = prompt.clone()
    logps = []
    for t in range(T0 + n_new - 1):
        e = model.E[out[:, t]]
        m = model.lam[None, :, None] * m + \
            model.trace_scale[None, :, None] * e[:, None, :].to(torch.complex64)
        c = torch.stack([m.real, m.imag], dim=2).reshape(B, 2 * G * d)
        z = torch.tanh(c @ model.Q.t()).unsqueeze(1)
        u = model.drive(z)
        # Training relaxes every position from a zero hidden state.  Carrying
        # h across time here would make generation optimize a different model.
        h = model.relax(z, u, None, None, cfg.free_sweeps)
        lg = model.readout(h[:, -1, -1])
        if t >= T0 - 1:
            if top_k:
                v, _ = lg.topk(top_k, dim=-1)
                lg = lg.masked_fill(lg < v[:, -1:], float('-inf'))
            lsm = torch.log_softmax(lg / temperature, dim=-1)
            nxt = torch.multinomial(lsm.exp(), 1)
            logps.append(lsm.gather(-1, nxt))
            out = torch.cat([out, nxt], dim=1)
    return out[:, T0:], torch.cat(logps, dim=1)


# --------------------------------------------------------------------------- #
# if __name__ == "__main__":
#     torch.manual_seed(0)
#     cfg = CortexConfig(vocab_size=128, d_model=64, n_layers=3,
#                        free_sweeps=8, nudge_sweeps=6)
#     model = CortexLM(cfg)
#     batch = torch.randint(0, 128, (4, 48))          # sanity: overfit one batch
#     for step in range(60):
#         upd = compute_update(model, batch)
#         apply_update(model, upd, lr=1.0, trust=0.05)
#         if step % 10 == 0:
#             print(step, {k: round(v, 5) for k, v in upd.stats.items()})
