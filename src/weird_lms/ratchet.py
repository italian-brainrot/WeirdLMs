"""Ratchet-LM: a transformer trunk with exact finite-state linear cores.

The central update is Bayesian linear regression with optional precision
forgetting.  For a feature ``phi_t``, target ``v_t`` and decay ``rho_t``::

    prediction = phi_t @ inv(P) @ b       # before observing token t
    P <- rho_t * P + phi_t phi_t^T
    b <- rho_t * b + phi_t v_t^T

The chunked implementation below is an exact algebraic rearrangement of that
recurrence (up to the small Cholesky jitter), not a delta-rule approximation.
It returns causal predictions, predictive variances, and the carried state.
All core arithmetic is float32 (or float64 when requested by the input), even
when the surrounding network runs under autocast.

This module implements exact cores, residual timescale banks, uncertainty,
and a hybrid attention trunk.  The output head remains an ordinary
cross-entropy head; a full vocabulary-sized Bayesian output-head posterior is
still a separate proposal.  Muon optimization is provided by ``muon.py`` and
can be selected by the shared trainer without changing this model's forward
pass.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class RatchetConfig:
    # These names deliberately match TransformerConfig so the shared TinyBrain
    # data stream, evaluation, and generation code can be reused.
    vocab_size: int = 257  # UTF-8 bytes 0..255 plus EOS 256
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0

    # Ratchet core shape.  None means one core feature per attention head.
    d_head: Optional[int] = None
    d_value: Optional[int] = None
    chunk_size: int = 32
    n_banks: int = 1
    # A positive floor is important: whitening by cumulative decay is
    # numerically meaningless at exactly zero.  The memory layer adaptively
    # shortens chunks for very small positive floors.
    bank_rho_min: tuple[float, ...] = (0.95, 0.90)
    lam: float = 1.0
    jitter: float = 1e-4
    attn_every: int = 4  # 0 = pure linear trunk
    tie_embeddings: bool = False
    use_uncertainty_gate: bool = False
    rope_theta: float = 10000.0
    resid_scale: bool = True

    def __post_init__(self) -> None:
        for name in (
            "vocab_size", "d_model", "n_layers", "n_heads", "d_ff",
            "max_seq_len", "chunk_size", "n_banks",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_head is None:
            self.d_head = self.d_model // self.n_heads
        if self.d_value is None:
            self.d_value = self.d_head
        if self.d_head < 1 or self.d_value < 1:
            raise ValueError("d_head and d_value must be positive")
        if self.d_model // self.n_heads % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.d_head % 2:
            raise ValueError("d_head must be even when RoPE is applied to core keys")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.attn_every < 0:
            raise ValueError("attn_every must be non-negative")
        if self.lam <= 0 or self.jitter <= 0 or self.rope_theta <= 0:
            raise ValueError("lam, jitter, and rope_theta must be positive")
        if not self.bank_rho_min:
            raise ValueError("bank_rho_min must contain at least one decay floor")
        for floor in self.bank_rho_min:
            if not 0.0 < floor <= 1.0:
                raise ValueError("bank decay floors must be in (0, 1]")


# ---------------------------------------------------------------------------
# Norms and rotary embeddings
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq: int, theta: float = 10000.0):
        super().__init__()
        if dim % 2:
            raise ValueError("RoPE dimension must be even")
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        freqs = torch.outer(torch.arange(max_seq).float(), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:seq_len].to(device), self.sin[:seq_len].to(device)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE to ``(batch, heads, time, dim)`` tensors."""
    cos = torch.cat((cos, cos), dim=-1)[None, None, :, :]
    sin = torch.cat((sin, sin), dim=-1)[None, None, :, :]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


# ---------------------------------------------------------------------------
# Exact conjugate core
# ---------------------------------------------------------------------------
def _core_dtype(*tensors: torch.Tensor) -> torch.dtype:
    # Preserve float64 for reference tests and high-precision experiments;
    # never run Cholesky in bf16/fp16.
    return torch.float64 if any(t.dtype == torch.float64 for t in tensors) else torch.float32


def _spd_inverse(P: torch.Tensor, jitter: float) -> torch.Tensor:
    """Invert a symmetric positive-definite precision without explicit inv()."""
    eye = torch.eye(P.shape[-1], device=P.device, dtype=P.dtype).expand_as(P)
    P = 0.5 * (P + P.transpose(-1, -2))
    try:
        L = torch.linalg.cholesky(P)
    except RuntimeError:
        # This is only a numerical fallback.  Valid Ratchet configurations
        # stay SPD by construction; the retry helps float32 long streams.
        L = torch.linalg.cholesky(P + (10.0 * jitter) * eye)
    return torch.cholesky_solve(eye, L)


def _cholesky_spd(matrix: torch.Tensor, jitter: float) -> torch.Tensor:
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    matrix = 0.5 * (matrix + matrix.transpose(-1, -2))
    try:
        return torch.linalg.cholesky(matrix + jitter * eye)
    except RuntimeError:
        return torch.linalg.cholesky(matrix + (100.0 * jitter) * eye)


def conjugate_core_chunked(
    phi: torch.Tensor,
    val: torch.Tensor,
    rho: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int,
    jitter: float = 1e-4,
    return_var: bool = False,
    return_info: bool = False,
):
    """Evaluate the exact gated RLS recurrence in causal Cholesky chunks.

    Shapes are ``phi=(B,H,T,d)``, ``val=(B,H,T,dv)``, ``rho=(B,H,T)``,
    ``P=(B,H,d,d)`` and ``b=(B,H,d,dv)``.  ``P`` and ``b`` are the state
    *before* the first token.  The returned state is after the last token.

    The decay convention is important.  Within a chunk, with
    ``g_t=prod_{u<=t} rho_u``, ``psi_t=phi_t/sqrt(g_t)`` and
    ``vtilde_t=v_t/sqrt(g_t)``, the carried state is
    ``P <- g_C (P + Psi^T Psi)`` and
    ``b <- g_C (b + Psi^T Vtilde)``.  The raw (not whitened) query is used in
    the prediction Gram matrix; this is what makes the gated predictions match
    the literal recurrence.

    Return conventions are kept compatible with the proposal:
    ``(out, P, b)`` normally, ``(out, var, P, b)`` with ``return_var=True``.
    If ``return_info=True``, the log-determinant information is inserted
    before the state: ``(out, info, P, b)`` or ``(out, var, info, P, b)``.
    Information is ``0.5 logdet(I + Psi P^-1 Psi^T)`` summed over chunks.
    """
    if phi.ndim != 4 or val.ndim != 4 or rho.ndim != 3:
        raise ValueError("phi/val must be (B,H,T,d)/(B,H,T,dv), rho must be (B,H,T)")
    B, H, T, d = phi.shape
    if val.shape[:3] != (B, H, T) or rho.shape != (B, H, T):
        raise ValueError("phi, val, and rho batch/head/time shapes differ")
    dv = val.shape[-1]
    if P.shape != (B, H, d, d) or b.shape != (B, H, d, dv):
        raise ValueError("P or b has an incompatible shape")
    if T == 0:
        out = phi.new_empty((B, H, 0, dv), dtype=_core_dtype(phi, val))
        if return_var:
            var = phi.new_empty((B, H, 0), dtype=out.dtype)
        info = phi.new_zeros((B, H), dtype=out.dtype)
        if return_var and return_info:
            return out, var, info, P, b
        if return_var:
            return out, var, P, b
        if return_info:
            return out, info, P, b
        return out, P, b
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if jitter <= 0:
        raise ValueError("jitter must be positive")

    dtype = _core_dtype(phi, val, rho, P, b)
    phi, val, rho, P, b = (t.to(dtype) for t in (phi, val, rho, P, b))
    if not bool(torch.isfinite(rho).all()):
        raise ValueError("rho must contain only finite values")
    # A zero decay makes the precision singular after a rank-one update.  The
    # exact whitened-Cholesky representation requires a positive decay; the
    # model enforces this in its configuration and here for direct callers.
    if bool((rho <= 0).any()) or bool((rho > 1).any()):
        raise ValueError("rho values must be in (0, 1] for the exact chunk kernel")

    dev = phi.device
    outs: list[torch.Tensor] = []
    vars_: list[torch.Tensor] = []
    infos: list[torch.Tensor] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        p = phi[:, :, start:end]  # raw queries, (B,H,C,d)
        v = val[:, :, start:end]
        r = rho[:, :, start:end]

        g = torch.cumprod(r, dim=-1)
        gm = torch.cat((torch.ones_like(g[..., :1]), g[..., :-1]), dim=-1)
        sg = g.sqrt().unsqueeze(-1)
        psi = p / sg
        vt = v / sg
        Pinv = _spd_inverse(P, jitter)
        psiP = psi @ Pinv
        K = psiP @ psi.transpose(-1, -2)
        eye = torch.eye(C, device=dev, dtype=dtype)
        L = _cholesky_spd(K + eye, jitter)

        rhs = vt - psiP @ b
        z = torch.linalg.solve_triangular(L, rhs, upper=False)
        V = (p @ Pinv) @ psi.transpose(-1, -2)
        # V L^{-T}, followed by the strictly-lower causal mask.  The mask is
        # applied after the triangular solve, not before it.
        Tm = torch.linalg.solve_triangular(
            L, V.transpose(-1, -2), upper=False
        ).transpose(-1, -2)
        causal = torch.tril(torch.ones(C, C, device=dev, dtype=dtype), diagonal=-1)
        pred = (p @ Pinv) @ b + (Tm * causal) @ z
        outs.append(pred)

        if return_var:
            # Predictive variance before observing each token.  The upper
            # triangle removes current/future observations from the full
            # Cholesky solve; gm restores the decayed prior scale.
            Z = torch.linalg.solve_triangular(L, psiP @ p.transpose(-1, -2), upper=False)
            base = ((p @ Pinv) * p).sum(-1)
            var = (base - (torch.triu(Z, diagonal=1) ** 2).sum(-2)) / gm
            vars_.append(var.clamp_min(0.0))
        if return_info:
            infos.append(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1))

        gC = g[..., -1].unsqueeze(-1).unsqueeze(-1)
        P = gC * (P + psi.transpose(-1, -2) @ psi)
        b = gC * (b + psi.transpose(-1, -2) @ vt)

    out = torch.cat(outs, dim=2)
    if return_var and return_info:
        return out, torch.cat(vars_, dim=2), torch.stack(infos, dim=-1).sum(-1), P, b
    if return_var:
        return out, torch.cat(vars_, dim=2), P, b
    if return_info:
        return out, torch.stack(infos, dim=-1).sum(-1), P, b
    return out, P, b


def conjugate_core_step(
    phi: torch.Tensor,
    val: torch.Tensor,
    rho: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    jitter: float = 1e-4,
):
    """One literal streaming RLS step, useful for caches and reference tests.

    ``phi=(B,H,d)``, ``val=(B,H,dv)``, ``rho=(B,H)``.  Returns
    ``(prediction, variance, new_P, new_b)``.  Unlike the chunk kernel this
    function also provides a simple reference for the exact update convention.
    """
    if phi.ndim != 3 or val.ndim != 3 or rho.ndim != 2:
        raise ValueError("phi/val must be (B,H,d)/(B,H,dv), rho must be (B,H)")
    B, H, d = phi.shape
    dv = val.shape[-1]
    if val.shape[:2] != (B, H) or rho.shape != (B, H):
        raise ValueError("phi, val, and rho batch/head shapes differ")
    if P.shape != (B, H, d, d) or b.shape != (B, H, d, dv):
        raise ValueError("P or b has an incompatible shape")
    dtype = _core_dtype(phi, val, rho, P, b)
    phi, val, rho, P, b = (t.to(dtype) for t in (phi, val, rho, P, b))
    if bool((rho <= 0).any()) or bool((rho > 1).any()):
        raise ValueError("rho values must be in (0, 1]")
    Pinv = _spd_inverse(P, jitter)
    pred = torch.matmul(phi.unsqueeze(-2), torch.matmul(Pinv, b)).squeeze(-2)
    var = (torch.matmul(phi.unsqueeze(-2), Pinv).squeeze(-2) * phi).sum(-1).clamp_min(0.0)
    P = rho[..., None, None] * P + phi[..., :, None] * phi[..., None, :]
    b = rho[..., None, None] * b + phi[..., :, None] * val[..., None, :]
    return pred, var, P, b


# ---------------------------------------------------------------------------
# Ratchet memory and trunk blocks
# ---------------------------------------------------------------------------
class RatchetMemory(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.n_heads
        self.d = int(cfg.d_head)
        self.dv = int(cfg.d_value)
        self.inner = self.H * self.dv
        self.n_banks = cfg.n_banks
        self.k_proj = nn.Linear(cfg.d_model, self.H * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, self.H * self.n_banks, bias=True)
        self.o_gate = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.o_proj = nn.Linear(self.inner, cfg.d_model, bias=False)
        # Core features can have a different width from attention heads, so
        # give them their own RoPE table rather than assuming equal widths.
        self.core_rope = RotaryEmbedding(self.d, cfg.max_seq_len, cfg.rope_theta)
        if cfg.use_uncertainty_gate:
            self.u_gate = nn.Linear(cfg.d_model, self.H, bias=True)
        self.register_buffer("eye_d", torch.eye(self.d), persistent=False)

    def _chunk_size(self, rho_min: float) -> int:
        # Keep cumulative whitening factors above roughly 1e-4.  This changes
        # only the chunk partition, never the exact recurrence or its result.
        if rho_min >= 0.999999:
            return self.cfg.chunk_size
        limit = max(1, int(math.log(1e-4) / math.log(rho_min)))
        return max(1, min(self.cfg.chunk_size, limit))

    def forward(
        self, x: torch.Tensor, rope=None, return_var: bool = False
    ):
        B, T, _ = x.shape
        H, d, dv = self.H, self.d, self.dv
        k = self.k_proj(x).view(B, T, H, d).transpose(1, 2)  # B,H,T,d
        cos, sin = self.core_rope(T, x.device)
        # RoPE is applied to both key and query features.  The core remains
        # exact because its feature map is simply time-dependent.
        k, _ = apply_rope(k, k, cos, sin)
        k = F.normalize(k, dim=-1)
        v = self.v_proj(x).view(B, T, H, dv).transpose(1, 2)
        gates = torch.sigmoid(self.g_proj(x)).view(B, T, H, self.n_banks).transpose(1, 2)

        read_total = torch.zeros(B, H, T, dv, device=x.device, dtype=torch.float32)
        var_total = torch.zeros(B, H, T, device=x.device, dtype=torch.float32)
        info_total = torch.zeros(B, H, device=x.device, dtype=torch.float32)
        target = v
        need_var = return_var or self.cfg.use_uncertainty_gate
        for bank in range(self.n_banks):
            rho_min = self.cfg.bank_rho_min[bank % len(self.cfg.bank_rho_min)]
            rho = rho_min + (1.0 - rho_min) * gates[..., bank]
            Pb = self.cfg.lam * self.eye_d.to(dtype=torch.float32).expand(B, H, d, d).clone()
            bb = torch.zeros(B, H, d, dv, device=x.device, dtype=torch.float32)
            chunk = self._chunk_size(rho_min)
            if need_var:
                out, var, info, Pb, bb = conjugate_core_chunked(
                    k, target, rho, Pb, bb, chunk, self.cfg.jitter,
                    return_var=True, return_info=True,
                )
                var_total = var_total + var
                info_total = info_total + info
            else:
                out, Pb, bb = conjugate_core_chunked(
                    k, target, rho, Pb, bb, chunk, self.cfg.jitter,
                )
            read_total = read_total + out
            # Residual memory ladder: later banks model what earlier timescale
            # banks could not read, while every bank remains an exact RLS core.
            target = v - read_total

        if self.cfg.use_uncertainty_gate:
            # A high predictive key variance reduces the memory gain.  This is
            # a small routing hook, not a claimed calibrated posterior over
            # vocabulary logits.
            variance = var_total / self.n_banks  # B,H,T
            u_logit = self.u_gate(x).view(B, T, H)
            gain = torch.sigmoid(u_logit - torch.log1p(variance).transpose(1, 2))
            read_total = read_total * gain.transpose(1, 2).unsqueeze(-1)

        out = read_total.transpose(1, 2).reshape(B, T, self.inner).to(x.dtype)
        out = out * torch.sigmoid(self.o_gate(x))
        out = self.o_proj(out)
        if return_var:
            return out, {
                "variance": var_total / self.n_banks,
                "information": info_total / self.n_banks,
            }
        return out


class CausalAttention(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.H = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        cos, sin = rope(T, x.device)
        q, k = apply_rope(q, k, cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        o = o.transpose(1, 2).reshape(B, T, self.H * self.dh)
        return self.o_proj(o)


class SwiGLU(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        hidden = cfg.d_ff
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)) * self.fc3(x))


class RatchetBlock(nn.Module):
    def __init__(self, cfg: RatchetConfig, use_attn: bool):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = CausalAttention(cfg) if use_attn else RatchetMemory(cfg)
        self.use_attn = use_attn
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, rope, return_var: bool = False):
        h = self.norm1(x)
        if self.use_attn:
            x = x + self.dropout(self.mixer(h, rope))
            aux = None
        else:
            mixed = self.mixer(h, rope, return_var=return_var)
            if return_var:
                mixed, aux = mixed
            else:
                aux = None
            x = x + self.dropout(mixed)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return (x, aux) if return_var else x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RatchetLM(nn.Module):
    architecture = "ratchet"

    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(
            cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        self.blocks = nn.ModuleList(
            RatchetBlock(
                cfg,
                use_attn=(cfg.attn_every > 0 and (i + 1) % cfg.attn_every == 0),
            )
            for i in range(cfg.n_layers)
        )
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self.apply(self._init_weights)
        if cfg.resid_scale:
            scale = (2 * cfg.n_layers) ** -0.5
            for block in self.blocks:
                block.mixer.o_proj.weight.data *= scale
                block.mlp.fc2.weight.data *= scale

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, return_aux: bool = False):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, time)")
        time = input_ids.shape[1]
        if time < 1 or time > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length must be in [1, {self.cfg.max_seq_len}], got {time}"
            )
        x = self.embed(input_ids)
        aux_blocks = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, self.rope, return_var=True)
                if aux is not None:
                    aux_blocks.append(aux)
            else:
                x = block(x, self.rope)
        logits = self.head(self.norm(x))
        if return_aux:
            return logits, {"blocks": aux_blocks}
        return logits

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    num_params = parameter_count

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate by recomputing the finite context (simple, correct baseline)."""
        self.eval()
        for _ in range(max_new_tokens):
            context = tokens[:, -self.cfg.max_seq_len:]
            logits = self.forward(context)[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                threshold = torch.topk(logits, top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, -float("inf"))
            if temperature > 0:
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            else:
                next_id = logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, next_id), dim=1)
        return tokens


# ---------------------------------------------------------------------------
# Portable checkpoints
# ---------------------------------------------------------------------------
def save_model_checkpoint(path: str | os.PathLike[str], model: RatchetLM, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "architecture": "ratchet",
        "model_config": asdict(model.cfg),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **extra,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model_checkpoint(
    path: str | os.PathLike[str], device: torch.device | str = "cpu"
) -> tuple[RatchetLM, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RatchetConfig(**payload["model_config"])
    model = RatchetLM(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model, payload


__all__ = [
    "RatchetConfig",
    "RatchetLM",
    "RatchetMemory",
    "apply_rope",
    "conjugate_core_chunked",
    "conjugate_core_step",
    "load_model_checkpoint",
    "save_model_checkpoint",
]
