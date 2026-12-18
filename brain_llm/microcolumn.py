"""Elastic sparse microcolumn bank for Brain-LLM."""

from __future__ import annotations

import operator

import torch
import torch.nn as nn
import torch.nn.functional as F


class ElasticMicrocolumnBank(nn.Module):
    """Sparse top-k routed bank of SwiGLU microcolumns with elastic topology."""

    def __init__(self, d_model: int, n_microcolumns: int, d_mc: int, top_k: int):
        super().__init__()
        if d_model <= 0 or n_microcolumns <= 0 or d_mc <= 0 or top_k <= 0:
            raise ValueError("all dimensions must be positive")

        self.d_model = int(d_model)
        self.n_microcolumns = int(n_microcolumns)
        self.d_mc = int(d_mc)
        self.top_k = min(int(top_k), self.n_microcolumns)

        M, D, H = self.n_microcolumns, self.d_model, self.d_mc
        std = D ** -0.5

        self.router = nn.Parameter(torch.empty(M, D))
        self.w_gate = nn.Parameter(torch.empty(M, D, H))
        self.w_up = nn.Parameter(torch.empty(M, D, H))
        self.w_down = nn.Parameter(torch.empty(M, H, D))

        with torch.no_grad():
            for p in (self.router, self.w_gate, self.w_up, self.w_down):
                p.normal_(mean=0.0, std=std)

        self.register_buffer("router_bias", torch.zeros(M))
        self.register_buffer("usage_ema", torch.full((M,), 1.0 / M))
        self.register_buffer("energy_ema", torch.ones(M))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        mc_mask: torch.Tensor | None = None,
        top_k_override: int | None = None,
    ) -> torch.Tensor:
        if x.dim() < 2 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected x with last dim {self.d_model}, got {tuple(x.shape)}")

        orig_shape = x.shape
        D = self.d_model
        M = self.n_microcolumns
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        if mc_mask is not None:
            mc_mask = mc_mask.to(device=x.device, dtype=torch.bool)
            if mc_mask.numel() != M:
                raise ValueError(f"mc_mask must have {M} elements")
            active_count = int(mc_mask.sum().item())
        else:
            active_count = M

        if active_count <= 0:
            raise ValueError("at least one microcolumn must be active")
        requested_k = self.top_k if top_k_override is None else int(top_k_override)
        # Always keep k >= 1 and k <= active_count so topk never selects a
        # masked-out microcolumn.
        k = max(1, min(requested_k, active_count))

        scores = x_flat @ self.router.T + self.router_bias
        if mc_mask is not None:
            # FP16-safe masking: ``-1e9`` overflows float16 (max magnitude
            # 65504); ``finfo.min`` is exactly representable in every dtype.
            scores = scores.masked_fill(
                ~mc_mask.unsqueeze(0), torch.finfo(scores.dtype).min
            )

        top_scores, top_idx = torch.topk(scores, k=k, dim=-1)
        # Routing weights are always normalised in float32 (fp16 softmax
        # underflows / NaNs), then cast back to the activation dtype.
        weights = F.softmax(top_scores.float(), dim=-1).to(x.dtype)  # (N, k)

        record_stats = self.training and mc_mask is None
        counts = None
        energy_sum = None
        energy_cnt = None

        if N == 1:
            # Single-token inference: gather only the k selected microcolumns.
            idx = top_idx[0]  # (k,)
            wg = self.w_gate[idx]  # (k, D, H)
            wu = self.w_up[idx]  # (k, D, H)
            wd = self.w_down[idx]  # (k, H, D)

            xr = x_flat.expand(k, D).unsqueeze(1)  # (k, 1, D)
            h = F.silu(torch.bmm(xr, wg)) * torch.bmm(xr, wu)  # (k, 1, H)
            delta = torch.bmm(h, wd).squeeze(1)  # (k, D)

            out = (weights[0].unsqueeze(-1) * delta).sum(dim=0, keepdim=True)  # (1, D)

            if record_stats:
                counts = torch.zeros(M, device=x.device, dtype=torch.float32)
                energy_sum = torch.zeros(M, device=x.device, dtype=torch.float32)
                energy_cnt = torch.zeros(M, device=x.device, dtype=torch.float32)
                counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
                norms = delta.detach().norm(dim=-1).to(torch.float32)
                energy_sum.index_add_(0, idx, norms)
                energy_cnt.index_add_(0, idx, torch.ones_like(norms))
        else:
            # Training/prefill: sort (token, slot) pairs by microcolumn, group
            # with a single split per microcolumn, and write all outputs back
            # with one index_add (no per-microcolumn nonzero/sync loop).
            out_dtype = x.dtype
            H = self.d_mc
            flat_m = top_idx.reshape(-1)
            flat_w = weights.reshape(-1)
            row_ids = (
                torch.arange(N, device=x.device)
                .unsqueeze(1)
                .expand(N, k)
                .reshape(-1)
            )
            counts_t = torch.bincount(flat_m, minlength=M)
            counts_list = counts_t.tolist()
            order = torch.argsort(flat_m)
            sorted_rows = row_ids[order]
            sorted_w = flat_w[order]
            sorted_x = x_flat.index_select(0, sorted_rows)

            w_gu_all = torch.cat([self.w_gate, self.w_up], dim=-1)
            chunks = torch.split(sorted_x, counts_list, dim=0)

            if record_stats:
                counts = torch.zeros(M, device=x.device, dtype=torch.float32)
                energy_sum = torch.zeros(M, device=x.device, dtype=torch.float32)
                energy_cnt = torch.zeros(M, device=x.device, dtype=torch.float32)

            deltas = []
            for m in range(M):
                n_m = counts_list[m]
                if n_m == 0:
                    continue
                xs = chunks[m]
                gu = xs @ w_gu_all[m]  # (n_m, 2H)
                g_act, u_act = torch.split(gu, H, dim=-1)
                h = F.silu(g_act) * u_act  # (n_m, H)
                delta = h @ self.w_down[m]  # (n_m, D)
                deltas.append(delta)

                if record_stats:
                    with torch.no_grad():
                        counts[m] = float(n_m)
                        norms = delta.detach().norm(dim=-1).to(torch.float32)
                        energy_sum[m] = norms.sum()
                        energy_cnt[m] = float(n_m)

            if deltas:
                sorted_out = torch.cat(deltas, dim=0) * sorted_w.unsqueeze(-1)
            else:
                sorted_out = torch.zeros(
                    0, D, device=x.device, dtype=out_dtype
                )
            out = torch.zeros(
                N, D, device=x.device, dtype=out_dtype
            ).index_add(0, sorted_rows, sorted_out)

        if record_stats:
            self._update_routing_stats(counts, energy_sum, energy_cnt)

        return out.reshape(*orig_shape[:-1], D)

    @torch.no_grad()
    def _update_routing_stats(
        self,
        counts: torch.Tensor,
        energy_sum: torch.Tensor,
        energy_cnt: torch.Tensor,
    ) -> None:
        M = self.n_microcolumns
        total = counts.sum().clamp_min(1.0)
        load = counts / total

        obs_energy = self.energy_ema.to(device=energy_sum.device, dtype=torch.float32).clone()
        seen = energy_cnt > 0
        if bool(seen.any()):
            obs_energy[seen] = energy_sum[seen] / energy_cnt[seen]

        usage = self.usage_ema.to(device=load.device, dtype=torch.float32)
        energy = self.energy_ema.to(device=load.device, dtype=torch.float32)

        usage.mul_(0.98).add_(load, alpha=0.02)
        energy.mul_(0.98).add_(obs_energy, alpha=0.02)
        self.usage_ema.copy_(usage.to(self.usage_ema.dtype))
        self.energy_ema.copy_(energy.to(self.energy_ema.dtype))

        target = torch.full_like(load, 1.0 / M)
        self.router_bias.add_(
            (0.002 * torch.sign(target - load)).to(self.router_bias.dtype)
        )

    # ------------------------------------------------------------------
    # Elastic topology
    # ------------------------------------------------------------------
    def _rebuild(
        self,
        router: torch.Tensor,
        router_bias: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        usage_ema: torch.Tensor,
        energy_ema: torch.Tensor,
    ) -> None:
        M = int(router.shape[0])
        self.n_microcolumns = M
        self.top_k = min(self.top_k, M)

        self.router = nn.Parameter(router.detach().clone())
        self.w_gate = nn.Parameter(w_gate.detach().clone())
        self.w_up = nn.Parameter(w_up.detach().clone())
        self.w_down = nn.Parameter(w_down.detach().clone())

        self.register_buffer("router_bias", router_bias.detach().clone())
        self.register_buffer("usage_ema", usage_ema.detach().clone())
        self.register_buffer("energy_ema", energy_ema.detach().clone())

    def _normalize_idx(self, idx: int) -> int:
        M = self.n_microcolumns
        i = operator.index(idx)
        if i < 0:
            i += M
        if not (0 <= i < M):
            raise IndexError(f"microcolumn index {idx} out of range for M={M}")
        return i

    def grow_microcolumn(self, noise_std: float = 0.02) -> int:
        M = self.n_microcolumns
        with torch.no_grad():
            r = self.router.detach()
            wg = self.w_gate.detach()
            wu = self.w_up.detach()
            wd = self.w_down.detach()

            new_router = (
                r.mean(dim=0)
                + noise_std * torch.randn(self.d_model, device=r.device, dtype=r.dtype)
            )
            new_wg = wg.mean(dim=0) + noise_std * torch.randn(
                self.d_model, self.d_mc, device=wg.device, dtype=wg.dtype
            )
            new_wu = wu.mean(dim=0) + noise_std * torch.randn(
                self.d_model, self.d_mc, device=wu.device, dtype=wu.dtype
            )
            new_wd = wd.mean(dim=0) + noise_std * torch.randn(
                self.d_mc, self.d_model, device=wd.device, dtype=wd.dtype
            )

            new_router_param = torch.cat([r, new_router.unsqueeze(0)], dim=0)
            new_wg_param = torch.cat([wg, new_wg.unsqueeze(0)], dim=0)
            new_wu_param = torch.cat([wu, new_wu.unsqueeze(0)], dim=0)
            new_wd_param = torch.cat([wd, new_wd.unsqueeze(0)], dim=0)

            new_bias = torch.cat(
                [self.router_bias.detach(), torch.zeros(1, device=r.device, dtype=self.router_bias.dtype)]
            )
            new_usage = torch.cat(
                [
                    self.usage_ema.detach(),
                    torch.full((1,), 1.0 / (M + 1), device=r.device, dtype=self.usage_ema.dtype),
                ]
            )
            new_usage = new_usage / new_usage.sum().clamp_min(1e-12)
            new_energy = torch.cat(
                [
                    self.energy_ema.detach(),
                    torch.ones(1, device=r.device, dtype=self.energy_ema.dtype),
                ]
            )

            self._rebuild(
                new_router_param,
                new_bias,
                new_wg_param,
                new_wu_param,
                new_wd_param,
                new_usage,
                new_energy,
            )
        return M

    def merge_microcolumns(self, keep_idx: int, drop_idx: int) -> None:
        keep = self._normalize_idx(keep_idx)
        drop = self._normalize_idx(drop_idx)
        if keep == drop:
            raise ValueError("keep_idx and drop_idx must differ")

        M = self.n_microcolumns
        with torch.no_grad():
            def merge_and_remove(t: torch.Tensor) -> torch.Tensor:
                t = t.detach().clone()
                t[keep] = 0.5 * (t[keep] + t[drop])
                return torch.cat([t[:drop], t[drop + 1 :]], dim=0)

            router = merge_and_remove(self.router)
            w_gate = merge_and_remove(self.w_gate)
            w_up = merge_and_remove(self.w_up)
            w_down = merge_and_remove(self.w_down)

            bias = self.router_bias.detach().clone()
            bias[keep] = 0.5 * (bias[keep] + bias[drop])
            bias = torch.cat([bias[:drop], bias[drop + 1 :]], dim=0)

            usage = self.usage_ema.detach().clone()
            usage[keep] = 0.5 * (usage[keep] + usage[drop])
            usage = torch.cat([usage[:drop], usage[drop + 1 :]], dim=0)
            usage = usage / usage.sum().clamp_min(1e-12)

            energy = self.energy_ema.detach().clone()
            energy[keep] = 0.5 * (energy[keep] + energy[drop])
            energy = torch.cat([energy[:drop], energy[drop + 1 :]], dim=0)

            self._rebuild(router, bias, w_gate, w_up, w_down, usage, energy)

    def prune_microcolumn(self, drop_idx: int) -> None:
        drop = self._normalize_idx(drop_idx)
        if self.n_microcolumns <= 1:
            raise ValueError("cannot prune the last microcolumn")

        with torch.no_grad():
            def remove(t: torch.Tensor) -> torch.Tensor:
                t = t.detach()
                return torch.cat([t[:drop], t[drop + 1 :]], dim=0)

            router = remove(self.router)
            w_gate = remove(self.w_gate)
            w_up = remove(self.w_up)
            w_down = remove(self.w_down)

            bias = remove(self.router_bias)
            usage = remove(self.usage_ema)
            usage = usage / usage.sum().clamp_min(1e-12)
            energy = remove(self.energy_ema)

            self._rebuild(router, bias, w_gate, w_up, w_down, usage, energy)

    # ------------------------------------------------------------------
    # Parameter accounting
    # ------------------------------------------------------------------
    def total_params(self) -> int:
        return int(
            self.router.numel()
            + self.w_gate.numel()
            + self.w_up.numel()
            + self.w_down.numel()
        )

    def active_params(self) -> int:
        per_mc = int(self.w_gate[0].numel() + self.w_up[0].numel() + self.w_down[0].numel())
        return int(self.router.numel() + self.top_k * per_mc)
