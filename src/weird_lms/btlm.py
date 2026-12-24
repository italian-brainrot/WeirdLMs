"""Boosted-tree language model (BTLM).

BTLM is deliberately *not* a transformer.  It combines a closed-form,
count-based n-gram language model with an ensemble of multi-output regression
trees.  The trees predict a fixed +/-1 output code; no autograd, optimizer, or
learned embedding is used.

The implementation in this module follows the design in Downloads/BTLM.md, with
several correctness fixes: all fixed tensors are registered buffers, the
random-projection convolutions are depthwise and strictly causal, copy features
use explicit position tensors, and candidate pools never index the internal PAD
id.  A training batch is scored with the count base from *before* that batch;
counts are updated only after the trees have been fitted.  This avoids the
otherwise easy-to-miss target leak in a post-update boosting offset.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK63 = (1 << 63) - 1


def mix64(x: torch.Tensor) -> torch.Tensor:
    """Cheap integer avalanche hash.

    int64 arithmetic intentionally wraps.  The final mask keeps the result
    non-negative so it can also be used as a table index.
    """
    x = x & MASK63
    x = (x * 2654435761 + 2246822519) & MASK63
    x = x ^ (x >> 29)
    x = (x * 3266489917) & MASK63
    x = x ^ (x >> 32)
    return x & MASK63


@dataclass
class BTLMConfig:
    vocab_size: int = 257  # 256 bytes + EOS

    # Fixed feature map.
    ctx_order: int = 4
    rp_short: int = 24
    rp_long: int = 16
    short_window: int = 8
    long_window: int = 128
    decay_short: float = 0.80
    decay_long: float = 0.97
    max_pair_len: int = 1024
    bi_hash_buckets: int = 4096
    tri_hash_buckets: int = 16384

    # Closed-form count-based base model.
    ngram_orders: int = 3
    ngram_bits: int = 18
    ngram_hashes: int = 2
    ngram_beta: float = 8.0
    base_candidates: int = 384

    # Frozen output code: index bits | random bits | surface-form bits.
    code_random_bits: int = 32
    code_surface_bits: int = 32

    # Multi-output histogram Newton boosting.
    trees_per_update: int = 4
    max_depth: int = 6
    eta: float = 0.30
    l2: float = 4.0
    gamma: float = 0.5
    min_child_weight: float = 0.25
    min_child_samples: int = 16
    max_bins: int = 32
    max_cat_bins: int = 32
    colsample: float = 0.7
    subsample: float = 1.0
    max_leaf_value: float = 0.6

    # Runtime/memory controls.
    chunk_tokens: int = 2048
    tree_block: int = 16
    hist_feat_chunk: int = 8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        if self.ctx_order < 1 or self.ngram_orders < 1:
            raise ValueError("ctx_order and ngram_orders must be positive")
        if self.rp_short < 0 or self.rp_long < 0:
            raise ValueError("random-projection dimensions cannot be negative")
        if self.short_window < 1 or self.long_window < 1:
            raise ValueError("projection windows must be positive")
        if self.ngram_bits < 1 or self.ngram_hashes < 1:
            raise ValueError("n-gram table settings must be positive")
        if self.base_candidates < 1:
            raise ValueError("base_candidates must be positive")
        if self.code_random_bits < 0 or self.code_surface_bits < 0:
            raise ValueError("code bit counts cannot be negative")
        if self.max_depth < 1 or self.max_bins < 2 or self.max_cat_bins < 2:
            raise ValueError("tree depth and bin counts are too small")
        if not 0 < self.colsample <= 1 or not 0 < self.subsample <= 1:
            raise ValueError("colsample and subsample must be in (0, 1]")
        if self.chunk_tokens < 1 or self.tree_block < 1 or self.hist_feat_chunk < 1:
            raise ValueError("runtime chunk sizes must be positive")


@dataclass
class _Tree:
    # Heap-indexed full binary tree.  feat=-1 denotes an unsplit internal node;
    # such nodes route left during inference.
    feat: torch.Tensor
    thr: torch.Tensor
    leaf: torch.Tensor  # [n_leaves, B], already multiplied by eta
    depth: int
    cb: int = 0


class _Batch:
    __slots__ = ("Xnum", "Xcat", "hctx", "extra", "y", "shape")

    def __init__(self, Xnum, Xcat, hctx, extra, y, shape):
        self.Xnum, self.Xcat = Xnum, Xcat
        self.hctx, self.extra, self.y = hctx, extra, y
        self.shape = shape


class BTLM(nn.Module):
    """Boosted-tree autoregressive language model.

    Public API intentionally mirrors the design document::

        update(input_ids, train_mask)  # closed-form boosting round
        score(input_ids)               # [batch, time] log probabilities
        generate(prompt, ...)          # newly generated token ids
        save(path) / BTLM.load(path)

    ``input_ids`` contains real vocabulary ids only.  ``PAD`` is an internal
    feature value and is never a target.
    """

    def __init__(self, cfg: BTLMConfig, token_bytes: Optional[Sequence[bytes]] = None):
        super().__init__()
        self.cfg = cfg
        V = cfg.vocab_size
        self.PAD = V
        if token_bytes is None:
            # The trainer supplies explicit byte strings (including EOS).  This
            # fallback is useful for the original 256-byte smoke test.
            token_bytes = [bytes([i % 256]) for i in range(V)]
            if V > 256:
                token_bytes = token_bytes[:256] + [b""] * (V - 256)
        self.token_bytes = list(token_bytes)
        if len(self.token_bytes) != V:
            raise ValueError("token_bytes must have vocab_size entries")

        dev = torch.device(cfg.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("BTLMConfig requested CUDA but CUDA is unavailable")
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)

        # Feature layout.
        K = cfg.ctx_order
        self.num_names = (
            ["pos_frac", "log_pos", "is_start"]
            + [f"ctx_cnt_{k}" for k in range(1, cfg.ngram_orders + 1)]
            + [f"conf_{k}" for k in range(1, cfg.ngram_orders + 1)]
            + ["base_top1", "base_mass", "a0"]
            + ["ind_found", "ind_dist", "copy_cnt", "copy_dist"]
            + [f"rps_{i}" for i in range(cfg.rp_short)]
            + [f"rpl_{i}" for i in range(cfg.rp_long)]
        )
        self.cat_names = (
            [f"prev_{k}" for k in range(1, K + 1)]
            + ["bi_hash", "tri_hash", "base_argmax", "ind_tok", "byte_cls"]
        )
        self.Fn, self.Fc = len(self.num_names), len(self.cat_names)
        self.F = self.Fn + self.Fc
        self.cat_nvals = (
            [V + 1] * K
            + [cfg.bi_hash_buckets, cfg.tri_hash_buckets, V + 1, V + 1, 24]
        )
        self.n_bins = max(cfg.max_bins, cfg.max_cat_bins)

        # Fixed random projections.  PAD has a zero embedding.
        d = cfg.rp_short + cfg.rp_long
        R = torch.randint(0, 2, (V + 1, d), generator=g).float() * 2 - 1
        R[V] = 0.0
        self.register_buffer("R", R)
        for name, width, decay in (
            ("k_short", cfg.rp_short, cfg.decay_short),
            ("k_long", cfg.rp_long, cfg.decay_long),
        ):
            window = cfg.short_window if name == "k_short" else cfg.long_window
            if width:
                w = torch.tensor(
                    [decay ** (window - 1 - m) for m in range(window)],
                    dtype=torch.float32,
                )
                w = w / w.sum()
                kern = w.view(1, 1, window).repeat(width, 1, 1)
            else:
                kern = torch.empty(0, 1, window)
            self.register_buffer(name, kern)

        self.register_buffer("byte_cls", self._build_byte_classes())

        # A single frozen codebook is sufficient for the design.  Keeping it as
        # a buffer is important: plain tensor lists do not follow Module.to().
        self.register_buffer("codebook", self._build_codes(g))
        self.B = self.codebook.shape[1]

        # Count tables.  Access through properties so Module.to() cannot leave
        # stale tensor references in Python lists.
        size = 1 << cfg.ngram_bits
        self.tbl = size
        self.register_buffer("uni_cnt", torch.zeros(V))
        for k in range(cfg.ngram_orders):
            self.register_buffer(f"ctxN_{k}", torch.zeros(size))
            self.register_buffer(
                f"pair_{k}", torch.zeros(cfg.ngram_hashes * size)
            )
        self.register_buffer(
            "_pool", torch.arange(min(cfg.base_candidates, V), dtype=torch.long)
        )

        # Binning state.  Categorical maps are buffers too.
        self.register_buffer(
            "edges", torch.full((self.Fn, cfg.max_bins - 1), float("inf"))
        )
        for j, nvals in enumerate(self.cat_nvals):
            self.register_buffer(
                f"cat_map_{j}", torch.zeros(nvals, dtype=torch.int32)
            )
        self._bins_fitted = False

        self.trees: List[_Tree] = []
        self._groups: Dict[Tuple[int, int], List[int]] = {}
        self._stacks: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}
        self.n_updates = 0

        self.to(dev)
        # Keep one portable CPU generator.  Random indices are moved to the
        # compute device when needed; this makes CUDA checkpoints load on CPU
        # (and vice versa) without trying to deserialize a CUDA RNG state.
        self._rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)

    @property
    def ctxN(self) -> List[torch.Tensor]:
        return [getattr(self, f"ctxN_{k}") for k in range(self.cfg.ngram_orders)]

    @property
    def pairCM(self) -> List[torch.Tensor]:
        return [getattr(self, f"pair_{k}") for k in range(self.cfg.ngram_orders)]

    @property
    def cat_maps(self) -> List[torch.Tensor]:
        return [getattr(self, f"cat_map_{j}") for j in range(self.Fc)]

    @property
    def codebooks(self) -> List[torch.Tensor]:
        # Compatibility with the original design's single-codebook API.
        return [self.codebook]

    # ------------------------------------------------------------------ static builders
    def _build_byte_classes(self) -> torch.Tensor:
        V = self.cfg.vocab_size
        out = torch.full((V + 1,), 16, dtype=torch.long)

        def cls(b: int) -> int:
            c = chr(b)
            if c == "\n":
                return 1
            if c.isspace():
                return 2
            if c.isdigit():
                return 3
            if c.islower():
                return 4
            if c.isupper():
                return 5
            if b < 128:
                return 6
            return 7

        for v in range(V):
            b = self.token_bytes[v]
            if len(b) == 0:
                out[v] = 0
            else:
                out[v] = cls(b[0]) + (8 if len(b) > 1 else 0)
        return out

    def _build_codes(self, g: torch.Generator) -> torch.Tensor:
        """Build C in {-1,+1}^{V x B} without learning any code parameters."""
        V = self.cfg.vocab_size
        idx = torch.arange(V)
        nb = max(1, math.ceil(math.log2(max(2, V))))
        index_bits = (
            ((idx[:, None] >> torch.arange(nb)[None, :]) & 1).float() * 2 - 1
        )
        if self.cfg.code_random_bits:
            rand_bits = (
                torch.randint(
                    0, 2, (V, self.cfg.code_random_bits), generator=g
                ).float()
                * 2
                - 1
            )
        else:
            rand_bits = torch.empty(V, 0)

        ns = self.cfg.code_surface_bits
        surface_rand = (
            torch.randint(0, 2, (V, ns), generator=g).float() * 2 - 1
            if ns
            else torch.empty(V, 0)
        )
        if ns and any(len(b) for b in self.token_bytes):
            tok_id: List[int] = []
            gram_h: List[int] = []
            for v, b in enumerate(self.token_bytes):
                grams = [bytes([c]) for c in b] + [
                    b[i : i + 2] for i in range(len(b) - 1)
                ]
                for gram in grams:
                    tok_id.append(v)
                    gram_h.append(int.from_bytes(gram, "little") + 1)
            if tok_id:
                ti = torch.tensor(tok_id, dtype=torch.long)
                gh = torch.tensor(gram_h, dtype=torch.long)
                acc = torch.zeros(V, ns)
                for j in range(ns):
                    h = mix64(gh * 1315423911 + (j + 1) * 2654435761)
                    sign = ((h >> 17) & 1).float() * 2 - 1
                    # Accumulate one surface-form bit column at a time.
                    acc[:, j].index_add_(0, ti, sign)
                surf = torch.where(
                    acc == 0, surface_rand, (acc > 0).float() * 2 - 1
                )
            else:
                surf = surface_rand
        else:
            surf = surface_rand
        return torch.cat([index_bits, rand_bits, surf], dim=1).contiguous()

    def _randperm(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.randperm(n, generator=self._rng).to(device)

    # ------------------------------------------------------------------ count base
    def _pair_idx(self, h: torch.Tensor, tok: torch.Tensor, r: int) -> torch.Tensor:
        return r * self.tbl + (
            mix64(h * 2654435761 + tok * 131 + r * 7919) % self.tbl
        )

    def _unigram(self) -> torch.Tensor:
        c = self.uni_cnt + 0.1
        return c / c.sum()

    def _refresh_pool(self) -> None:
        C = min(self.cfg.base_candidates, self.cfg.vocab_size)
        self._pool.copy_(self.uni_cnt.topk(C).indices.contiguous())

    def _base_parts(self, hctx: torch.Tensor, extra: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute interpolated candidate probabilities from current counts.

        ``pool`` may contain PAD in ``extra``.  PAD entries are explicitly
        masked, and all unigram lookups use a clamped safe id.  Each order's
        candidate distribution is normalized over valid candidates; if no
        candidate has a count, it falls back to the unigram restricted to the
        pool.  Thus the interpolated mass remains one (up to float error).
        """
        n, K = hctx.shape[0], self.cfg.ngram_orders
        beta, R = self.cfg.ngram_beta, self.cfg.ngram_hashes
        V = self.cfg.vocab_size
        Nk = torch.stack(
            [self.ctxN[k][hctx[:, k] % self.tbl] for k in range(K)], dim=1
        )
        lam = Nk / (Nk + beta)
        ak = torch.zeros_like(lam)
        rem = torch.ones(n, device=hctx.device)
        for k in reversed(range(K)):
            ak[:, k] = rem * lam[:, k]
            rem = rem * (1 - lam[:, k])

        pool = torch.cat(
            [self._pool[None, :].expand(n, -1), extra], dim=1
        )
        valid = pool < V
        safe_pool = pool.clamp(min=0, max=V - 1)
        uni = self._unigram()
        s = torch.zeros(n, pool.shape[1], device=hctx.device)
        for k in range(K):
            hh = hctx[:, k : k + 1]
            cnt = None
            for r in range(R):
                c = self.pairCM[k][self._pair_idx(hh, safe_pool, r)]
                cnt = c if cnt is None else torch.minimum(cnt, c)
            cnt = torch.where(valid, cnt, torch.zeros_like(cnt))
            # Normalizing raw count-min estimates is equivalent to dividing by
            # Nk first, but also handles collisions more gracefully.
            ml = torch.where(
                (Nk[:, k] > 0)[:, None] & valid, cnt, torch.zeros_like(cnt)
            )
            total = ml.sum(1, keepdim=True)
            fallback = uni[safe_pool] * valid
            fallback = fallback / fallback.sum(1, keepdim=True).clamp_min(1e-12)
            ml = torch.where(
                total > 0, ml / total.clamp_min(1e-12), fallback
            )
            s = s + ak[:, k : k + 1] * ml
        return dict(
            Nk=Nk,
            lam=lam,
            ak=ak,
            a0=rem,
            pool=pool,
            s=s,
            valid=valid,
        )

    def _full_base_probs(
        self, parts: Dict[str, torch.Tensor], uni: torch.Tensor,
        lo: int = 0, hi: Optional[int] = None,
    ) -> torch.Tensor:
        """Materialize a base probability tile, summing duplicate candidates."""
        if hi is None:
            hi = parts["a0"].shape[0]
        a0 = parts["a0"][lo:hi, None]
        pool = parts["pool"][lo:hi]
        safe_pool = pool.clamp(min=0, max=self.cfg.vocab_size - 1)
        valid = parts["valid"][lo:hi]
        # ``out`` already contains the a0 unigram fallback for every token.
        # Add only the interpolated n-gram mass here; adding a0*uni[pool] a
        # second time would make the distribution sum to more than one.
        probs = parts["s"][lo:hi] * valid
        out = a0 * uni[None, :]
        out.scatter_add_(1, safe_pool, probs)
        return out

    def _base_stats(
        self, parts: Dict[str, torch.Tensor], uni: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        top1 = torch.empty(parts["a0"].shape[0], device=parts["a0"].device)
        argmax = torch.empty_like(top1, dtype=torch.long)
        for lo in range(0, top1.numel(), self.cfg.chunk_tokens):
            hi = min(lo + self.cfg.chunk_tokens, top1.numel())
            p = self._full_base_probs(parts, uni, lo, hi)
            top1[lo:hi], argmax[lo:hi] = p.max(1)
        return top1, argmax

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def _prepare(self, ids: torch.Tensor) -> _Batch:
        cfg = self.cfg
        ids = ids.to(self.R.device).long()
        if ids.dim() == 1:
            ids = ids[None, :]
        if ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if ids.numel() and (ids.min() < 0 or ids.max() >= cfg.vocab_size):
            raise ValueError("input_ids contains an invalid vocabulary id")
        B, T = ids.shape
        dev, K = ids.device, cfg.ctx_order
        M = B * T

        # Shifted context tokens: prev[:,t,k-1] = x_{t-k}.  The count
        # base may request more orders than the categorical feature map.
        context_width = max(K, cfg.ngram_orders)
        prev = torch.full((B, T, context_width), self.PAD, dtype=torch.long, device=dev)
        for k in range(1, context_width + 1):
            if T > k:
                prev[:, k:, k - 1] = ids[:, : T - k]

        # Context hashes for the count-based base.
        hs, h = [], prev[:, :, 0] + 1
        for k in range(cfg.ngram_orders):
            if k > 0:
                h = mix64(h * 31 + prev[:, :, k - 1] + 1)
            hs.append(h.reshape(M))
        hctx = torch.stack(hs, dim=1)

        # Previous tokens are copy candidates.  PAD is masked in _base_parts.
        extra = prev[:, :, : min(4, K)].reshape(M, -1)
        parts = self._base_parts(hctx, extra)
        uni = self._unigram()
        top1, base_argmax = self._base_stats(parts, uni)
        base_mass = 1 - parts["a0"]

        # Fixed decaying random-projection bags.  Convolution is depthwise;
        # the one-step shift makes every feature strictly causal.
        d = cfg.rp_short + cfg.rp_long
        if d:
            e = self.R[ids].transpose(1, 2)  # [B,d,T]
            bags = []
            if cfg.rp_short:
                o = F.conv1d(
                    e[:, : cfg.rp_short], self.k_short,
                    padding=cfg.short_window - 1, groups=cfg.rp_short,
                )[:, :, :T]
                o = torch.cat([torch.zeros_like(o[:, :, :1]), o[:, :, :-1]], dim=2)
                bags.append(o.transpose(1, 2).reshape(M, -1))
            else:
                bags.append(torch.zeros(M, 0, device=dev))
            if cfg.rp_long:
                o = F.conv1d(
                    e[:, cfg.rp_short :], self.k_long,
                    padding=cfg.long_window - 1, groups=cfg.rp_long,
                )[:, :, :T]
                o = torch.cat([torch.zeros_like(o[:, :, :1]), o[:, :, :-1]], dim=2)
                bags.append(o.transpose(1, 2).reshape(M, -1))
            else:
                bags.append(torch.zeros(M, 0, device=dev))
            rps, rpl = bags
        else:
            rps = torch.zeros(M, 0, device=dev)
            rpl = torch.zeros(M, 0, device=dev)

        # Copy and induction features.  Dimensions are [batch, query t, j].
        t_idx = torch.arange(T, device=dev)
        ind_tok = torch.full((B, T), self.PAD, dtype=torch.long, device=dev)
        ind_found = torch.zeros(B, T, device=dev)
        ind_dist = torch.zeros(B, T, device=dev)
        copy_cnt = torch.zeros(B, T, device=dev)
        copy_dist = torch.zeros(B, T, device=dev)
        if T <= cfg.max_pair_len and T > 2:
            jt = t_idx[None, None, :]
            tt = t_idx[None, :, None]
            eq1 = (ids[:, None, :] == prev[:, :, 0:1]) & (jt < tt)
            copy_cnt = eq1.sum(-1).float()
            last1 = torch.where(
                eq1, jt + 1, torch.zeros_like(jt)
            ).expand(B, T, T).amax(-1)
            copy_dist = torch.where(
                last1 > 0,
                (t_idx[None, :] - last1 + 1).clamp(min=0).float(),
                torch.zeros_like(copy_cnt),
            )
            if K >= 2:
                nxt = torch.cat(
                    [ids[:, 1:], torch.full((B, 1), self.PAD, dtype=torch.long, device=dev)],
                    dim=1,
                )
                m2 = (
                    (ids[:, None, :] == prev[:, :, 1:2])
                    & (nxt[:, None, :] == prev[:, :, 0:1])
                    & (jt <= tt - 3)
                )
                last2 = torch.where(
                    m2, jt + 1, torch.zeros_like(jt)
                ).expand(B, T, T).amax(-1)
                found = last2 > 0
                gathered = ids.gather(1, (last2 + 1).clamp(max=T - 1))
                ind_tok = torch.where(found, gathered, ind_tok)
                ind_found = found.float()
                ind_dist = torch.where(
                    found,
                    (t_idx[None, :] - last2 + 1).clamp(min=0).float(),
                    ind_dist,
                )

        # Numeric features.
        pos = t_idx[None, :].expand(B, T).reshape(M).float()
        Nk = parts["Nk"]
        num = [
            (pos / max(1, T - 1))[:, None],
            torch.log1p(pos)[:, None],
            (pos == 0).float()[:, None],
        ]
        num += [torch.log1p(Nk[:, k])[:, None] for k in range(cfg.ngram_orders)]
        num += [parts["lam"][:, k][:, None] for k in range(cfg.ngram_orders)]
        num += [top1[:, None], base_mass[:, None], parts["a0"][:, None]]
        num += [
            ind_found.reshape(M, 1),
            torch.log1p(ind_dist.reshape(M, 1)),
            torch.log1p(copy_cnt.reshape(M, 1)),
            torch.log1p(copy_dist.reshape(M, 1)),
        ]
        num += [rps, rpl]
        Xnum = torch.cat(num, dim=1).float()

        # Categorical features.
        p = prev[:, :, :K].reshape(M, K)
        # Hashed context features use PAD when a short categorical context
        # does not contain the requested previous token.
        p1 = p[:, 1] if K > 1 else torch.full_like(p[:, 0], self.PAD)
        p2 = p[:, min(2, K - 1)] if K > 1 else torch.full_like(p[:, 0], self.PAD)
        bi = mix64(p[:, 0] * 131 + p1 + 7) % cfg.bi_hash_buckets
        tri = mix64(p[:, 0] * 131 + p1 * 17 + p2 + 11) % cfg.tri_hash_buckets
        cats = [p[:, k] for k in range(K)] + [
            bi,
            tri,
            base_argmax,
            ind_tok.reshape(M),
            self.byte_cls[p[:, 0]],
        ]
        Xcat = torch.stack(cats, dim=1).long()
        assert Xnum.shape[1] == self.Fn and Xcat.shape[1] == self.Fc
        return _Batch(Xnum, Xcat, hctx, extra, ids.reshape(M), (B, T))

    @torch.no_grad()
    def _base_update(
        self, batch: _Batch, rows: torch.Tensor, w: torch.Tensor
    ) -> None:
        y = batch.y[rows]
        h = batch.hctx[rows]
        self.uni_cnt.index_add_(0, y, w)
        for k in range(self.cfg.ngram_orders):
            ctx = self.ctxN[k]
            ctx.index_add_(0, h[:, k] % self.tbl, w)
            pair = self.pairCM[k]
            for r in range(self.cfg.ngram_hashes):
                pair.index_add_(0, self._pair_idx(h[:, k], y, r), w)

    def _base_logp_tile(
        self, parts: Dict[str, torch.Tensor], uni: torch.Tensor, lo: int, hi: int
    ) -> torch.Tensor:
        p = self._full_base_probs(parts, uni, lo, hi)
        return p.clamp_min(1e-12).log()

    # ------------------------------------------------------------------ binning
    @torch.no_grad()
    def _fit_bins(self, Xnum: torch.Tensor, Xcat: torch.Tensor, G: torch.Tensor, H: torch.Tensor) -> None:
        cfg = self.cfg
        n = Xnum.shape[0]
        sel = self._randperm(n, Xnum.device)[: min(n, 4096)]
        q = torch.linspace(0, 1, cfg.max_bins + 1, device=Xnum.device)[1:-1]
        edges = torch.quantile(Xnum[sel], q, dim=0).T.contiguous()
        self.edges.copy_(edges)

        dirv = G.sum(0)
        dirv = dirv / (dirv.norm() + 1e-9)
        for j, nv in enumerate(self.cat_nvals):
            col = Xcat[:, j]
            cnt = torch.bincount(col, minlength=nv).to(G.dtype)
            Gc = torch.zeros(nv, G.shape[1], device=G.device).index_add_(0, col, G)
            Hc = torch.zeros(nv, device=G.device).index_add_(0, col, H.mean(1))
            score = (Gc @ dirv) / (Hc + cfg.l2)
            k = min(cfg.max_cat_bins - 1, nv)
            keep = cnt.topk(k).indices
            order = keep[score[keep].argsort()]
            m = torch.full((nv,), k, dtype=torch.int32, device=G.device)
            m[order] = torch.arange(k, dtype=torch.int32, device=G.device)
            setattr(self, f"cat_map_{j}", m)
        self._bins_fitted = True

    @torch.no_grad()
    def _bin(self, Xnum: torch.Tensor, Xcat: torch.Tensor) -> torch.Tensor:
        cols = [torch.bucketize(Xnum[:, f].contiguous(), self.edges[f]) for f in range(self.Fn)]
        cols += [self.cat_maps[j][Xcat[:, j]].long() for j in range(self.Fc)]
        return torch.stack(cols, dim=1).to(torch.int16)

    # ------------------------------------------------------------------ tree induction
    @torch.no_grad()
    def _fit_tree(
        self, Xb: torch.Tensor, G: torch.Tensor, H: torch.Tensor,
        eta: Optional[float] = None,
    ) -> _Tree:
        """Fit one multi-output histogram Newton tree.

        The split gain includes the parent term and gamma.  Histograms are
        built level by level, so all nodes at a level share a small set of
        index_add operations rather than requiring a Python loop per node.
        """
        cfg = self.cfg
        dev = Xb.device
        N, Fall = Xb.shape
        B = G.shape[1]
        depth = cfg.max_depth
        n_int = (1 << depth) - 1
        n_nodes = (1 << (depth + 1)) - 1
        nb = self.n_bins
        step_eta = cfg.eta if eta is None else float(eta)

        ft = min(Fall, max(1, int(round(Fall * cfg.colsample))))
        if Fall >= 4:
            ft = min(Fall, max(4, ft))
        fids = self._randperm(Fall, dev)[:ft].sort().values
        X = Xb[:, fids].contiguous()

        feat = torch.full((n_nodes,), -1, dtype=torch.long, device=dev)
        thr = torch.full((n_nodes,), nb, dtype=torch.long, device=dev)
        val = torch.zeros(n_nodes, B, device=dev)
        nG = torch.zeros(n_nodes, B, device=dev)
        nH = torch.zeros(n_nodes, B, device=dev)
        nN = torch.zeros(n_nodes, device=dev)
        node_f = torch.zeros(n_nodes, dtype=torch.long, device=dev)
        node_t = torch.zeros(n_nodes, dtype=torch.long, device=dev)
        node_sp = torch.zeros(n_nodes, dtype=torch.bool, device=dev)

        def leaf_value(g, h):
            return (-g / (h + cfg.l2)).clamp(-cfg.max_leaf_value, cfg.max_leaf_value)

        nG[0], nH[0], nN[0] = G.sum(0), H.sum(0), float(N)
        val[0] = leaf_value(nG[0], nH[0])
        nid = torch.zeros(N, dtype=torch.long, device=dev)
        active = torch.zeros(1, dtype=torch.long, device=dev)
        D = 2 * B + 1

        for _level in range(depth):
            if active.numel() == 0:
                break
            m = active.numel()
            loc = torch.full((n_nodes,), -1, dtype=torch.long, device=dev)
            loc[active] = torch.arange(m, device=dev)
            alive = nid >= 0
            l = loc[nid.clamp(min=0)]
            sel = alive & (l >= 0)
            if not sel.any():
                break
            Ls, Xs, Gs, Hs = l[sel], X[sel], G[sel], H[sel]
            ns = Ls.numel()

            # [active node, selected feature, bin, G/H/count ...]
            gh = torch.cat([Gs, Hs, torch.ones(ns, 1, device=dev)], dim=1)
            # Keep the output dimension intact so index_add can accumulate
            # [sample-feature, B gradients + B Hessians + count] rows.
            hist = torch.zeros(m * ft * nb, D, device=dev)
            base_idx = Ls * (ft * nb)
            for c0 in range(0, ft, cfg.hist_feat_chunk):
                c1 = min(ft, c0 + cfg.hist_feat_chunk)
                c = c1 - c0
                idx = (
                    base_idx[:, None]
                    + torch.arange(c0, c1, device=dev)[None, :] * nb
                    + Xs[:, c0:c1].long()
                )
                src = gh[:, None, :].expand(ns, c, D).reshape(ns * c, D)
                hist.index_add_(0, idx.reshape(-1), src)
            hist = hist.view(m, ft, nb, D)

            cG = hist[..., :B].cumsum(2)
            cH = hist[..., B : 2 * B].cumsum(2)
            cN = hist[..., 2 * B].cumsum(2)
            GL, HL, NL = cG[:, :, :-1], cH[:, :, :-1], cN[:, :, :-1]
            GT = nG[active].view(m, 1, 1, B)
            HT = nH[active].view(m, 1, 1, B)
            NT = nN[active].view(m, 1, 1)
            GR, HR, NR = GT - GL, HT - HL, NT - NL

            parent_gain = (GT * GT / (HT + cfg.l2)).sum(-1)
            gain = (
                GL * GL / (HL + cfg.l2) + GR * GR / (HR + cfg.l2)
            ).sum(-1) - parent_gain - cfg.gamma
            ok = (
                (NL >= cfg.min_child_samples)
                & (NR >= cfg.min_child_samples)
                & (HL.mean(-1) >= cfg.min_child_weight)
                & (HR.mean(-1) >= cfg.min_child_weight)
            )
            gain = gain.masked_fill(~ok, float("-inf"))
            bg, bi = gain.reshape(m, -1).max(1)
            bf, bt = bi // (nb - 1), bi % (nb - 1)
            split = bg > 0

            node_f[active], node_t[active], node_sp[active] = bf, bt, split
            si = split.nonzero(as_tuple=True)[0]
            if si.numel():
                sp = active[si]
                fs, ts = bf[si], bt[si]
                feat[sp], thr[sp] = fids[fs], ts
                gl, hl, nl = GL[si, fs, ts], HL[si, fs, ts], NL[si, fs, ts]
                gr, hr, nr = GR[si, fs, ts], HR[si, fs, ts], NR[si, fs, ts]
                lc, rc = 2 * sp + 1, 2 * sp + 2
                nG[lc], nH[lc], nN[lc] = gl, hl, nl
                nG[rc], nH[rc], nN[rc] = gr, hr, nr
                val[lc], val[rc] = leaf_value(gl, hl), leaf_value(gr, hr)
                active = torch.cat([lc, rc])
            else:
                active = active[:0]

            # Route every sample using the old node id.  Unsplit nodes become
            # inactive; split nodes go to the selected child.
            nc = nid.clamp(min=0)
            xv = X.gather(1, node_f[nc][:, None])[:, 0]
            right = (xv > node_t[nc]).long()
            nid = torch.where(
                (nid >= 0) & node_sp[nc],
                2 * nc + 1 + right,
                torch.full_like(nid, -1),
            )

        # Propagate leaf values through unsplit internal nodes.  Inference
        # routes those nodes left, so every reachable leaf has a value.
        for lvl in range(depth):
            idx = torch.arange(
                (1 << lvl) - 1, (1 << (lvl + 1)) - 1, device=dev
            )
            un = feat[idx] < 0
            if un.any():
                u = idx[un]
                val[2 * u + 1] = val[u]
                val[2 * u + 2] = val[u]
        leaf = (val[n_int:] * step_eta).contiguous()
        return _Tree(feat=feat, thr=thr, leaf=leaf, depth=depth, cb=0)

    def _add_tree(self, t: _Tree) -> None:
        i = len(self.trees)
        self.trees.append(t)
        self._groups.setdefault((t.cb, t.depth), []).append(i)
        self._stacks.clear()

    def _stack(self, key):
        if key not in self._stacks:
            ids = self._groups[key]
            self._stacks[key] = (
                torch.stack([self.trees[i].feat for i in ids]),
                torch.stack([self.trees[i].thr for i in ids]),
                torch.stack([self.trees[i].leaf for i in ids]),
            )
        return self._stacks[key]

    # ------------------------------------------------------------------ inference and gradients
    @torch.no_grad()
    def _tree_z(self, Xb: torch.Tensor) -> List[Tuple[int, torch.Tensor]]:
        if not self.trees:
            return []
        n, F_ = Xb.shape
        dev = Xb.device
        flat = Xb.reshape(-1)
        rowoff = (torch.arange(n, device=dev) * F_)[None, :]
        out = []
        for key in self._groups:
            cb, depth = key
            if cb != 0:
                raise ValueError("this implementation has one output codebook")
            featS, thrS, leafS = self._stack(key)
            n_int = (1 << depth) - 1
            B = leafS.shape[-1]
            z = torch.zeros(n, B, device=dev)
            for t0 in range(0, featS.shape[0], self.cfg.tree_block):
                t1 = min(featS.shape[0], t0 + self.cfg.tree_block)
                ft, th, lv = featS[t0:t1], thrS[t0:t1], leafS[t0:t1]
                tb = t1 - t0
                node = torch.zeros(tb, n, dtype=torch.long, device=dev)
                for _ in range(depth):
                    f = ft.gather(1, node)
                    t = th.gather(1, node)
                    xv = flat[rowoff + f.clamp(min=0)]
                    right = (f >= 0) & (xv > t)
                    node = 2 * node + 1 + right.long()
                li = (node - n_int).clamp(min=0)
                vals = lv.gather(1, li[..., None].expand(tb, n, B))
                z += vals.sum(0)
            out.append((cb, z))
        return out

    def _logits_tile(self, parts, uni, zs, lo, hi):
        lg = self._base_logp_tile(parts, uni, lo, hi)
        for cb, z in zs:
            if cb != 0:
                raise ValueError("this implementation has one output codebook")
            lg = lg + z[lo:hi] @ self.codebook.T
        return lg

    @torch.no_grad()
    def _grad_hess(
        self, batch, rows, parts, zs, w, target_probs
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        cfg = self.cfg
        n = rows.numel()
        B = self.B
        dev = rows.device
        G = torch.empty(n, B, device=dev)
        H = torch.empty(n, B, device=dev)
        uni = self._unigram()
        y = batch.y[rows]
        total, wsum = 0.0, 0.0
        for lo in range(0, n, cfg.chunk_tokens):
            hi = min(n, lo + cfg.chunk_tokens)
            lg = self._logits_tile(parts, uni, zs, lo, hi)
            lsm = torch.log_softmax(lg.float(), dim=-1)
            p = lsm.exp()
            wc = w[lo:hi]
            mu = p @ self.codebook
            if target_probs is None:
                Gy = self.codebook[y[lo:hi]]
                G[lo:hi] = wc[:, None] * (mu - Gy)
                total += -(
                    wc * lsm.gather(1, y[lo:hi, None])[:, 0]
                ).sum().item()
            else:
                q = target_probs[lo:hi]
                G[lo:hi] = wc[:, None] * (mu - q @ self.codebook)
                total += -(wc * (q * lsm).sum(1)).sum().item()
            H[lo:hi] = (
                wc.abs()[:, None] * (1 - mu * mu)
            ).clamp_min(1e-6)
            wsum += wc.abs().sum().item()
            del lg, lsm, p
        return G, H, total, wsum

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def update(
        self,
        input_ids: torch.Tensor,
        train_mask: torch.Tensor,
        *,
        weights: Optional[torch.Tensor] = None,
        advantages: Optional[torch.Tensor] = None,
        target_probs: Optional[torch.Tensor] = None,
        n_trees: Optional[int] = None,
        eta: Optional[float] = None,
        update_base: bool = True,
        report: bool = True,
    ) -> Dict[str, float]:
        """Add one closed-form boosting round.

        Features and the boosting offset use the count base from before this
        batch.  After fitting and reporting the round, the base counts are
        updated.  This is the leak-free version of the design's online update.
        """
        cfg = self.cfg
        ids = input_ids.to(self.R.device).long()
        if ids.dim() == 1:
            ids = ids[None, :]
        mask = train_mask.to(ids.device).float()
        if mask.dim() == 1:
            mask = mask[None, :]
        if mask.shape != ids.shape:
            raise ValueError("train_mask and input_ids must have the same shape")
        if advantages is not None:
            if weights is not None:
                raise ValueError("pass weights OR advantages, not both")
            w_full = -advantages.to(ids.device).float()
        else:
            w_full = (
                torch.ones_like(mask)
                if weights is None
                else weights.to(ids.device).float()
            )
        if w_full.shape != ids.shape:
            raise ValueError("weights/advantages must have the same shape as input_ids")

        batch = self._prepare(ids)  # pre-update base features
        rows = mask.reshape(-1).nonzero(as_tuple=True)[0]
        if rows.numel() < 2:
            return {"n_trees": float(len(self.trees)), "skipped": 1.0}
        w = (w_full * mask).reshape(-1)[rows]
        keep = w != 0
        rows, w = rows[keep], w[keep]
        if rows.numel() < 2:
            return {"n_trees": float(len(self.trees)), "skipped": 1.0}

        tp = None
        if target_probs is not None:
            tp = target_probs.to(ids.device).float().reshape(-1, cfg.vocab_size)[rows]

        # Crucially, this is the PRE-update base.  The base is updated only at
        # the end of this method, after gradients and leaf values are computed.
        parts = self._base_parts(batch.hctx[rows], batch.extra[rows])
        Xnum, Xcat = batch.Xnum[rows], batch.Xcat[rows]

        if not self._bins_fitted:
            G0, H0, _, _ = self._grad_hess(batch, rows, parts, [], w, tp)
            self._fit_bins(Xnum, Xcat, G0, H0)
            del G0, H0
        Xb = self._bin(Xnum, Xcat)

        zs = self._tree_z(Xb)
        z_total = (
            zs[0][1].clone()
            if zs
            else torch.zeros(rows.numel(), self.B, device=ids.device)
        )
        n_new = cfg.trees_per_update if n_trees is None else int(n_trees)
        if n_new < 0:
            raise ValueError("n_trees cannot be negative")
        step_eta = cfg.eta if eta is None else float(eta)
        loss_before = None
        for _ in range(n_new):
            if cfg.subsample < 1.0:
                k = max(2, int(rows.numel() * cfg.subsample))
                sub = self._randperm(rows.numel(), ids.device)[:k]
            else:
                sub = torch.arange(rows.numel(), device=ids.device)
            G, H, loss, wsum = self._grad_hess(
                batch, rows, parts, [(0, z_total)], w, tp
            )
            if loss_before is None:
                loss_before = loss / max(wsum, 1e-9)
            tree = self._fit_tree(Xb[sub], G[sub], H[sub], eta=step_eta)
            self._add_tree(tree)
            z_total += self._single_tree_z(Xb, tree)

        if loss_before is None:
            # A zero-tree update is useful for evaluation/initialization too.
            _, _, loss, wsum = self._grad_hess(
                batch, rows, parts, [(0, z_total)] if z_total is not None else [], w, tp
            )
            loss_before = loss / max(wsum, 1e-9)
        out = {
            "n_trees": float(len(self.trees)),
            "loss_before": float(loss_before),
            "n_tokens": float(rows.numel()),
        }
        if report:
            _, _, loss_a, wsum_a = self._grad_hess(
                batch, rows, parts, [(0, z_total)], w, tp
            )
            out["loss_after"] = float(loss_a / max(wsum_a, 1e-9))

        # Online count update happens last.  In particular, no target from this
        # batch is present in the base offset used for its own tree gradients.
        if update_base:
            self._base_update(batch, rows, w.abs().clamp(min=1e-3))
            self._refresh_pool()
        self.n_updates += 1
        return out

    @torch.no_grad()
    def _single_tree_z(self, Xb: torch.Tensor, t: _Tree) -> torch.Tensor:
        n, F_ = Xb.shape
        flat = Xb.reshape(-1)
        rowoff = torch.arange(n, device=Xb.device) * F_
        node = torch.zeros(n, dtype=torch.long, device=Xb.device)
        for _ in range(t.depth):
            f, th = t.feat[node], t.thr[node]
            xv = flat[rowoff + f.clamp(min=0)]
            right = (f >= 0) & (xv > th)
            node = 2 * node + 1 + right.long()
        li = (node - ((1 << t.depth) - 1)).clamp(min=0)
        return t.leaf[li]

    # ------------------------------------------------------------------ scoring and generation
    @torch.no_grad()
    def score(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return [batch, time] log P(x_t | x_<t)."""
        ids = input_ids.to(self.R.device).long()
        if ids.dim() == 1:
            ids = ids[None, :]
        batch = self._prepare(ids)
        parts = self._base_parts(batch.hctx, batch.extra)
        Xb = self._bin(batch.Xnum, batch.Xcat) if self._bins_fitted else None
        zs = self._tree_z(Xb) if Xb is not None else []
        uni = self._unigram()
        out = torch.empty(ids.numel(), device=ids.device)
        for lo in range(0, ids.numel(), self.cfg.chunk_tokens):
            hi = min(ids.numel(), lo + self.cfg.chunk_tokens)
            lg = self._logits_tile(parts, uni, zs, lo, hi)
            lsm = torch.log_softmax(lg.float(), dim=-1)
            out[lo:hi] = lsm.gather(1, batch.y[lo:hi, None])[:, 0]
        return out.view(ids.shape)

    @torch.no_grad()
    def perplexity(self, input_ids, mask=None) -> float:
        lp = self.score(input_ids)
        if mask is None:
            mask = torch.ones_like(lp)
        mask = mask.to(lp.device).float()
        return float(torch.exp(-(lp * mask).sum() / mask.sum().clamp(min=1)).item())

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        greedy: bool = False,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        ids = prompt.to(self.R.device).long()
        if ids.dim() == 1:
            ids = ids[None, :]
        if ids.dim() != 2 or ids.shape[1] < 1:
            raise ValueError("prompt must have shape [batch, time] with time >= 1")
        Bn, P = ids.shape
        alive = torch.ones(Bn, dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            batch = self._prepare(ids)
            T = ids.shape[1]
            rows = torch.arange(Bn, device=ids.device) * T + (T - 1)
            parts = self._base_parts(batch.hctx[rows], batch.extra[rows])
            Xb = (
                self._bin(batch.Xnum[rows], batch.Xcat[rows])
                if self._bins_fitted
                else None
            )
            zs = self._tree_z(Xb) if Xb is not None else []
            lg = self._logits_tile(parts, self._unigram(), zs, 0, Bn).float()
            lg = lg / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = lg.topk(min(top_k, lg.shape[-1]), dim=-1)
                lg = lg.masked_fill(lg < v[:, -1:], float("-inf"))
            if top_p < 1.0:
                sl, si = lg.sort(dim=-1, descending=True)
                sp = sl.softmax(-1)
                cp = sp.cumsum(-1)
                rm = cp - sp > top_p
                sl = sl.masked_fill(rm, float("-inf"))
                lg = torch.full_like(lg, float("-inf")).scatter_(1, si, sl)
            nxt = (
                lg.argmax(-1)
                if greedy
                else torch.multinomial(
                    lg.softmax(-1).cpu(), 1, generator=self._rng
                ).to(ids.device)[:, 0]
            )
            if eos_id is not None:
                nxt = torch.where(
                    alive, nxt, torch.full_like(nxt, eos_id)
                )
                alive &= nxt != eos_id
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            if eos_id is not None and not alive.any():
                break
        return ids[:, P:]

    # ------------------------------------------------------------------ persistence and introspection
    def _checkpoint_dict(self) -> dict:
        return {
            "format_version": 1,
            "cfg": asdict(self.cfg),
            "token_bytes": self.token_bytes,
            "buffers": {k: v.cpu() for k, v in self.state_dict().items()},
            "bins_fitted": self._bins_fitted,
            "n_updates": self.n_updates,
            "trees": [
                {
                    k: (v.cpu() if torch.is_tensor(v) else v)
                    for k, v in asdict(t).items()
                }
                for t in self.trees
            ],
            "rng_state": self._rng.get_state().cpu(),
        }

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        payload = self._checkpoint_dict()
        if extra is not None:
            payload["extra"] = extra
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, ck: dict, device: Optional[str] = None) -> "BTLM":
        cfg = BTLMConfig(**ck["cfg"])
        if device:
            cfg.device = device
        m = cls(cfg, token_bytes=ck["token_bytes"])
        m.load_state_dict(ck["buffers"])
        m._bins_fitted = ck["bins_fitted"]
        m.n_updates = ck["n_updates"]
        for d in ck["trees"]:
            m._add_tree(
                _Tree(
                    **{
                        k: (v.to(cfg.device) if torch.is_tensor(v) else v)
                        for k, v in d.items()
                    }
                )
            )
        m.to(cfg.device)
        if ck.get("rng_state") is not None:
            # CPU generator states are accepted by both CPU and CUDA generators
            # in current PyTorch; move explicitly for older versions.
            state = ck["rng_state"]
            try:
                m._rng.set_state(state)
            except (RuntimeError, ValueError):
                m._rng.set_state(state.to(m._rng.device))
        return m

    @staticmethod
    def load(path: str, device: Optional[str] = None) -> "BTLM":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return BTLM.from_checkpoint(ck, device=device)

    @staticmethod
    def load_with_extra(path: str, device: Optional[str] = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return BTLM.from_checkpoint(ck, device=device), ck.get("extra", {})

    def feature_importance(self, top: int = 20):
        names = self.num_names + self.cat_names
        cnt = torch.zeros(self.F)
        for t in self.trees:
            n_int = (1 << t.depth) - 1
            for f in t.feat[:n_int].tolist():
                if f >= 0:
                    cnt[f] += 1
        tot = cnt.sum().clamp(min=1)
        order = cnt.argsort(descending=True)[:top]
        return [(names[i], float(cnt[i] / tot)) for i in order.tolist() if cnt[i] > 0]

    def dump_tree(self, i: int = 0, max_depth: int = 3) -> str:
        t = self.trees[i]
        names = self.num_names + self.cat_names
        lines: List[str] = []

        def rec(node: int, d: int, prefix: str) -> None:
            if node >= (1 << t.depth) - 1 or d >= max_depth:
                return
            f, th = int(t.feat[node]), int(t.thr[node])
            if f < 0:
                lines.append(f"{prefix}leaf (unsplit)")
                return
            lines.append(f"{prefix}{names[f]} <= bin{th}")
            if d + 1 < max_depth:
                rec(2 * node + 1, d + 1, prefix + "  L ")
                rec(2 * node + 2, d + 1, prefix + "  R ")

        rec(0, 0, "")
        return "\n".join(lines[:64])


__all__ = ["BTLM", "BTLMConfig", "mix64"]
