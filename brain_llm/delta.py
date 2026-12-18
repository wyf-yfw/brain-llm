"""Hippocampal delta-rule sequence layer with fast chunk-parallel WY form."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HippocampalDeltaLayer(nn.Module):
    """Delta-rule sequence mixer with causal depthwise conv and gated output."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 32) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size
        self.eps = 1e-6

        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=4, groups=d_model, bias=True
        )
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.alpha_proj.bias.fill_(2.0)
            self.beta_proj.bias.fill_(-1.0)

        self.scale = nn.Parameter(torch.ones(self.d_head))

    @staticmethod
    def _fused_linear(
        x: torch.Tensor, projs: tuple[nn.Linear, ...]
    ) -> torch.Tensor:
        """Run several same-input Linear modules as one fused F.linear."""
        weight = torch.cat([p.weight for p in projs], dim=0)
        if any(p.bias is not None for p in projs):
            bias = torch.cat(
                [
                    p.bias
                    if p.bias is not None
                    else torch.zeros(
                        p.out_features, device=weight.device, dtype=weight.dtype
                    )
                    for p in projs
                ],
                dim=0,
            )
        else:
            bias = None
        return F.linear(x, weight, bias)

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.scale

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> dict:
        return {
            "S": torch.zeros(
                batch_size,
                self.n_heads,
                self.d_head,
                self.d_head,
                device=device,
                dtype=torch.float32,
            ),
            "conv": torch.zeros(
                batch_size, self.d_model, 3, device=device, dtype=dtype
            ),
        }

    def forward_step(
        self, x_step: torch.Tensor, state: dict, pos: int = 0
    ) -> tuple[torch.Tensor, dict]:
        if x_step.dim() == 3 and x_step.size(1) == 1:
            x_in = x_step.squeeze(1)
        else:
            x_in = x_step
        B, D = x_in.shape
        H, dk = self.n_heads, self.d_head
        dtype = x_in.dtype

        conv_in = torch.cat([state["conv"], x_in.unsqueeze(-1)], dim=-1)
        h = (conv_in * self.conv.weight.squeeze(1)).sum(dim=-1) + self.conv.bias
        h = F.silu(h)
        new_conv = conv_in[..., 1:]

        q = self.q_proj(h).view(B, H, dk)
        q = F.normalize(q, dim=-1, eps=self.eps)
        k = self.k_proj(h).view(B, H, dk)
        k = F.normalize(k, dim=-1, eps=self.eps)
        v = self.v_proj(h).view(B, H, dk)
        g = self.g_proj(h).view(B, H, dk)

        alpha = torch.sigmoid(self.alpha_proj(h))
        beta = torch.sigmoid(self.beta_proj(h))

        S = state["S"].to(torch.float32)
        alpha32 = alpha.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
        beta32 = beta.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
        k32 = k.to(torch.float32)
        v32 = v.to(torch.float32)
        q32 = q.to(torch.float32)

        S = alpha32 * S
        e = v32 - torch.matmul(S, k32.unsqueeze(-1)).squeeze(-1)
        S = S + beta32 * (e.unsqueeze(-1) * k32.unsqueeze(-2))
        y = torch.matmul(S, q32.unsqueeze(-1)).squeeze(-1).to(dtype)

        y = self._rmsnorm(y) * F.silu(g)
        out = self.o_proj(y.reshape(B, 1, D))
        return out, {"S": S, "conv": new_conv}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dk, C = self.n_heads, self.d_head, self.chunk_size

        h = x.transpose(1, 2)
        h = F.pad(h, (3, 0))
        h = F.silu(self.conv(h)).transpose(1, 2)

        qkv_g = self._fused_linear(
            h, (self.q_proj, self.k_proj, self.v_proj, self.g_proj)
        )
        q_out, k_out, v_out, g_out = qkv_g.split(D, dim=-1)
        q = F.normalize(
            q_out.view(B, T, H, dk).transpose(1, 2), dim=-1, eps=self.eps
        )
        k = F.normalize(
            k_out.view(B, T, H, dk).transpose(1, 2), dim=-1, eps=self.eps
        )
        v = v_out.view(B, T, H, dk).transpose(1, 2)
        g = g_out.view(B, T, H, dk).transpose(1, 2)

        ab = self._fused_linear(h, (self.alpha_proj, self.beta_proj))
        alpha_out, beta_out = ab.split(H, dim=-1)
        alpha = torch.sigmoid(alpha_out).transpose(1, 2)
        beta = torch.sigmoid(beta_out).transpose(1, 2)

        pad = (C - T % C) % C
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            alpha = F.pad(alpha, (0, pad), value=1.0)
            beta = F.pad(beta, (0, pad), value=0.0)
        T_pad = T + pad
        Nc = T_pad // C

        q = q.view(B, H, Nc, C, dk).to(torch.float32)
        k = k.view(B, H, Nc, C, dk).to(torch.float32)
        v = v.view(B, H, Nc, C, dk).to(torch.float32)
        alpha = alpha.view(B, H, Nc, C).to(torch.float32)
        beta = beta.view(B, H, Nc, C).to(torch.float32)

        log_a = torch.log(alpha.clamp_min(1e-6))
        g_cum = torch.cumsum(log_a, dim=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)

        eye = torch.ones(C, C, dtype=torch.bool, device=x.device)
        strict_mask = torch.tril(eye, diagonal=-1).view(1, 1, 1, C, C)
        incl_mask = torch.tril(eye, diagonal=0).view(1, 1, 1, C, C)

        decay_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9))
        decay_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9))

        kk = k @ k.transpose(-1, -2)
        M = torch.eye(C, dtype=torch.float32, device=x.device).view(1, 1, 1, C, C)
        M = M + beta.unsqueeze(-1) * decay_strict * kk

        exp_g = torch.exp(g_cum)
        q_scaled_all = exp_g.unsqueeze(-1) * q
        qk_causal_all = (q @ k.transpose(-1, -2)) * decay_incl
        g_last_all = g_cum[..., -1:]
        exp_g_last_all = torch.exp(g_last_all).unsqueeze(-1)
        u_dec_scale_all = torch.exp((g_last_all - g_cum).clamp(max=0.0)).unsqueeze(-1)
        rhs_v = beta.unsqueeze(-1) * v
        rhs_k = (beta * exp_g).unsqueeze(-1) * k
        rhs = torch.cat([rhs_v, rhs_k], dim=-1)
        sol = torch.linalg.solve_triangular(
            M, rhs, upper=False, unitriangular=True
        )
        U0 = sol[..., :dk]
        W = sol[..., dk:]

        S = torch.zeros(
            B, H, dk, dk, dtype=torch.float32, device=x.device
        )
        outs = []
        for c in range(Nc):
            K_c = k[:, :, c]
            S_t = S.transpose(-1, -2)
            U_c = U0[:, :, c] - W[:, :, c] @ S_t

            term1 = q_scaled_all[:, :, c] @ S_t
            term2 = qk_causal_all[:, :, c] @ U_c
            outs.append(term1 + term2)

            u_dec = U_c * u_dec_scale_all[:, :, c]
            S = (
                exp_g_last_all[:, :, c] * S
                + u_dec.transpose(-1, -2) @ K_c
            )

        y = torch.cat(outs, dim=2)[:, :, :T]
        y = y.to(x.dtype).transpose(1, 2)
        y = self._rmsnorm(y) * F.silu(g.transpose(1, 2))
        return self.o_proj(y.reshape(B, T, D))
