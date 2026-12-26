"""A small, conventional decoder-only transformer language model.

The default shape is deliberately close to ARC-LM's 1.9M-parameter TinyBrain
model.  The model uses a standard pre-norm transformer block, learned token and
position embeddings, causal scaled-dot-product attention, and an untied output
head.  It is implemented only with PyTorch; no external model zoo is needed.

``forward`` follows the usual language-model convention: for an input of shape
``(batch, time)``, it returns one next-token logit vector per input position.
Training therefore uses ``model(tokens[:, :-1])`` against ``tokens[:, 1:]``.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TransformerConfig:
    vocab_size: int = 257  # UTF-8 bytes 0..255 plus EOS 256
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class TransformerBlock(nn.Module):
    """Pre-norm causal attention and a GELU feed-forward residual block."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.attn_out = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.residual_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, width = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(
            batch, time, 3, self.n_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, time, width)
        x = x + self.residual_dropout(self.attn_out(attended))

        h = self.norm2(x)
        h = self.fc2(self.residual_dropout(F.gelu(self.fc1(h))))
        return x + self.residual_dropout(h)


class TransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.embedding_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg) for _ in range(cfg.n_layers)
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, time)")
        time = input_ids.shape[1]
        if time < 1 or time > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length must be in [1, {self.cfg.max_seq_len}], got {time}"
            )
        positions = torch.arange(time, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def save_model_checkpoint(path: str | os.PathLike[str], model: TransformerLM, **extra) -> None:
    """Atomically save a portable, CPU-tensor model checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_config": asdict(model.cfg),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **extra,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model_checkpoint(
    path: str | os.PathLike[str], device: torch.device | str = "cpu"
) -> tuple[TransformerLM, dict]:
    """Load a trusted transformer checkpoint and return ``(model, payload)``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TransformerConfig(**payload["model_config"])
    model = TransformerLM(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model, payload


__all__ = [
    "TransformerConfig",
    "TransformerLM",
    "load_model_checkpoint",
    "save_model_checkpoint",
]
