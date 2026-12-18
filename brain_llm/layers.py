"""Core layers for Brain-LLM: RMSNorm, RoPE, attention, and SwiGLU."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Normalization is computed in float32, then cast back to the input dtype.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f * rms * self.weight.float()
        return out.to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings with dynamically expandable cos/sin cache."""

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        init_max_len: int = 2048,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.base = float(base)

        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._build_cache(init_max_len)

    def _build_cache(self, seq_len: int) -> None:
        seq_len = max(int(seq_len), 1)
        device = self.inv_freq.device
        positions = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, self.inv_freq.to(device=device))
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)
        self.max_len = seq_len

    def _ensure_cache(self, seq_len: int) -> None:
        if seq_len > self.cos_cached.shape[0]:
            new_len = max(seq_len, self.cos_cached.shape[0] * 2)
            self._build_cache(new_len)

    def apply_rotary(
        self, x: torch.Tensor, pos_offset: int = 0
    ) -> torch.Tensor:
        """Apply rotary embeddings to x of shape (B, H, T, head_dim)."""
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected last dim {self.head_dim}, got {x.shape[-1]}"
            )
        t_len = x.shape[-2]
        start = int(pos_offset)
        end = start + t_len
        if start < 0:
            raise ValueError(f"pos_offset must be non-negative, got {pos_offset}")
        self._ensure_cache(end)

        cos = self.cos_cached[start:end].to(device=x.device, dtype=x.dtype)
        sin = self.sin_cached[start:end].to(device=x.device, dtype=x.dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.cat((out1, out2), dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional sliding window."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, t: torch.Tensor, batch: int, seq: int) -> torch.Tensor:
        return t.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        batch, seq, _ = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._split_heads(q, batch, seq)
        k = self._split_heads(k, batch, seq)
        v = self._split_heads(v, batch, seq)

        q = rope.apply_rotary(q, pos_offset=0)
        k = rope.apply_rotary(k, pos_offset=0)

        if self.window_size is None:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True
            )
        else:
            idx = torch.arange(seq, device=x.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.window_size)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        return self.o_proj(out)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[str, Any]:
        return {"k": None, "v": None}

    def forward_step(
        self,
        x_step: torch.Tensor,
        rope: RotaryEmbedding,
        state: Dict[str, Any],
        pos: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        batch = x_step.shape[0]

        qkv = self.qkv_proj(x_step)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._split_heads(q, batch, 1)
        k = self._split_heads(k, batch, 1)
        v = self._split_heads(v, batch, 1)

        q = rope.apply_rotary(q, pos_offset=pos)
        k = rope.apply_rotary(k, pos_offset=pos)

        prev_k = state.get("k")
        prev_v = state.get("v")
        if prev_k is not None:
            k = torch.cat((prev_k, k), dim=2)
        if prev_v is not None:
            v = torch.cat((prev_v, v), dim=2)

        if self.window_size is not None and k.shape[2] > self.window_size:
            k = k[:, :, -self.window_size :, :]
            v = v[:, :, -self.window_size :, :]

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(batch, 1, self.d_model)
        out = self.o_proj(out)

        new_state = {"k": k, "v": v}
        return out, new_state


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
