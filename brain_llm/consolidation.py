"""Hippocampal replay buffer and two-stage apoptosis guardrails."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


class HippocampalReplayBuffer:
    """Task-free replay buffer storing compact (x, y, loss) experiences."""

    def __init__(self, capacity: int = 128, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._rng = np.random.default_rng(int(seed))
        # x and y are stored as uint8 numpy arrays; loss as python float.
        self.x: List[np.ndarray] = []
        self.y: List[np.ndarray] = []
        self.loss: List[float] = []

    def __len__(self) -> int:
        return len(self.loss)

    @staticmethod
    def _to_uint8_np(t: torch.Tensor) -> np.ndarray:
        arr = t.detach().cpu().numpy()
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
        return arr

    def _trim(self) -> None:
        if len(self.loss) <= self.capacity:
            return
        n = len(self.loss)
        order = sorted(range(n), key=lambda i: self.loss[i], reverse=True)
        high_keep = max(1, self.capacity // 2)
        high_keep = min(high_keep, self.capacity, n)
        low_keep = self.capacity - high_keep

        selected = order[:high_keep]
        rest = order[high_keep:]
        if low_keep > 0 and rest:
            low_keep = min(low_keep, len(rest))
            chosen = self._rng.choice(np.asarray(rest, dtype=np.int64), size=low_keep, replace=False)
            selected.extend(int(i) for i in chosen)

        selected = sorted(int(i) for i in selected)
        self.x = [self.x[i] for i in selected]
        self.y = [self.y[i] for i in selected]
        self.loss = [self.loss[i] for i in selected]

    def add_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss: float,
        max_add: int = 2,
    ) -> None:
        if max_add <= 0:
            return
        batch = int(x.shape[0]) if x.dim() > 0 else 1
        if batch <= 0:
            return
        take = min(int(max_add), batch)
        idxs = self._rng.choice(batch, size=take, replace=False)
        for i in idxs:
            xi = x[i] if x.dim() > 0 else x
            yi = y[i] if y.dim() > 0 else y
            self.x.append(self._to_uint8_np(xi))
            self.y.append(self._to_uint8_np(yi))
            self.loss.append(float(loss))
        self._trim()

    def sample(self, batch_size: int, device: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(self) == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        weights = np.asarray(self.loss, dtype=np.float64) + 0.05
        weights = np.clip(weights, 1e-8, None)
        probs = weights / weights.sum()
        idxs = self._rng.choice(len(self), size=int(batch_size), replace=True, p=probs)
        x_np = np.stack([self.x[int(i)] for i in idxs])
        y_np = np.stack([self.y[int(i)] for i in idxs])
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        return x, y


def eval_probe_loss(
    model: torch.nn.Module,
    probe_batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    device: Any,
    mc_masks: Optional[Dict[int, torch.Tensor]] = None,
    top_k_overrides: Optional[Dict[int, int]] = None,
) -> float:
    """Average cross-entropy loss on probe batches under no_grad."""
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    use_autocast = torch.device(device).type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_autocast
        else nullcontext()
    )
    try:
        with torch.no_grad(), amp_ctx:
            for batch in probe_batches:
                x, y = batch[0], batch[1]
                x = x.to(device=device)
                y = y.to(device=device)
                if mc_masks is not None or top_k_overrides is not None:
                    _, loss = model(
                        x,
                        y,
                        mc_masks=mc_masks,
                        top_k_overrides=top_k_overrides,
                    )
                else:
                    _, loss = model(x, y)
                if loss is None:
                    continue
                if loss.dim() > 0:
                    loss = loss.mean()
                total += float(loss.detach().item())
                count += 1
    finally:
        if was_training:
            model.train()
    return float(total / max(count, 1))


def _replay_compensate(
    model: torch.nn.Module,
    replay_buffer: Optional[HippocampalReplayBuffer],
    device: Any,
    replay_steps: int,
    replay_lr: float,
    probe_batches: Optional[Iterable[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> None:
    """Short low-LR replay pass compensating a structural (topology) change."""
    if replay_buffer is None or len(replay_buffer) == 0 or int(replay_steps) <= 0:
        return
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        params = list(model.parameters())
    if not params:
        return

    probes = list(probe_batches) if probe_batches is not None else None
    pre_loss = (
        eval_probe_loss(model, probes, device, mc_masks=None)
        if probes is not None
        else None
    )
    # Keep snapshots on CPU so CUDA runs do not duplicate GPU memory.
    snapshot = [p.detach().to(device="cpu", copy=True) for p in params]

    use_cuda_amp = torch.device(device).type == "cuda"
    effective_lr = min(float(replay_lr), 5e-5)
    optimizer = torch.optim.AdamW(params, lr=effective_lr)
    scaler = None
    if use_cuda_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except Exception:
            scaler = torch.cuda.amp.GradScaler(enabled=True)

    model.train()
    with torch.enable_grad():
        for _step in range(int(replay_steps)):
            rx, ry = replay_buffer.sample(4, device)
            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_cuda_amp
                else nullcontext()
            )
            with amp_ctx:
                _, loss = model(rx, ry)
            if loss is None:
                break
            if loss.dim() > 0:
                loss = loss.mean()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
    model.eval()

    if probes is not None and pre_loss is not None:
        post_loss = eval_probe_loss(model, probes, device, mc_masks=None)
        if post_loss > float(pre_loss):
            with torch.no_grad():
                for p, snap in zip(params, snapshot):
                    p.copy_(snap)


def sleep_consolidate(
    model: torch.nn.Module,
    probe_batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    replay_buffer: Optional[HippocampalReplayBuffer] = None,
    tau: float = 0.005,
    cap_per_layer: int = 2,
    cand_k: int = 4,
    min_mc: Optional[int] = None,
    replay_steps: int = 6,
    replay_lr: float = 2e-4,
    device: Any = "cpu",
    adapt_top_k: bool = True,
    min_top_k_delta: int = 2,
    min_top_k: int = 4,
) -> Dict[str, Any]:
    """Two-stage apoptosis with replay compensation.

    Stage A physically prunes microcolumns whose removal keeps the probe loss
    change within ``tau``.  Stage B (``adapt_top_k``) then counterfactually
    probes a per-layer ``top_k - 1`` routing override and commits the
    contraction whenever its probe delta also stays within ``tau``, which
    lowers the per-token active parameter count without deleting weights.
    """
    probe_batches = list(probe_batches)
    mc_blocks = [
        (idx, block)
        for idx, block in enumerate(getattr(model, "blocks", []))
        if getattr(block, "is_microcolumn", False)
    ]

    before = model.count_params()
    params_before = int(before.get("total_params", 0))
    active_before = int(before.get("active_params", 0))
    mc_before = list(model.microcolumn_counts())
    topk_before = [int(block.ffn.top_k) for _idx, block in mc_blocks]
    probe_loss_before = eval_probe_loss(model, probe_batches, device, mc_masks=None)

    model.eval()
    killed = 0
    checks = 0
    spared = 0
    topk_shrinks = 0
    drift_limit = max(2.0 * float(tau), float(tau) + 0.005)

    device_t = torch.device(device)

    # ---- Stage A: physical microcolumn pruning -----------------------
    for layer_idx, block in mc_blocks:
        ffn = block.ffn
        effective_min_mc = max(int(min_mc or ffn.top_k), int(ffn.top_k))
        for _ in range(int(cap_per_layer)):
            M = int(ffn.n_microcolumns)
            if M <= effective_min_mc:
                break

            # R4: recompute base loss before each deletion.
            base_loss = eval_probe_loss(model, probe_batches, device, mc_masks=None)

            with torch.no_grad():
                usage = ffn.usage_ema.detach().to(dtype=torch.float32)
                energy = ffn.energy_ema.detach().to(dtype=torch.float32)
                scores = usage * energy
                k = min(int(cand_k), M)
                candidates = torch.argsort(scores, stable=True)[:k].tolist()

            best_idx = None
            best_delta = float("inf")
            best_cand_loss = float("inf")
            for cand in candidates:
                idx = int(cand)
                mask = torch.ones(M, dtype=torch.bool, device=device_t)
                mask[idx] = False
                cand_loss = eval_probe_loss(
                    model,
                    probe_batches,
                    device,
                    mc_masks={layer_idx: mask},
                )
                delta = float(cand_loss - base_loss)
                checks += 1
                if delta < best_delta:
                    best_delta = delta
                    best_cand_loss = float(cand_loss)
                    best_idx = idx

            if (
                best_idx is not None
                and best_delta <= float(tau)
                and (best_cand_loss - probe_loss_before) <= drift_limit
            ):
                ffn.prune_microcolumn(best_idx)
                killed += 1
                _replay_compensate(
                    model,
                    replay_buffer,
                    device,
                    replay_steps,
                    replay_lr,
                    probe_batches=probe_batches,
                )
            else:
                spared += 1
                break

    # ---- Stage B: adaptive top_k contraction -------------------------
    if adapt_top_k:
        max_delta = max(0, int(min_top_k_delta))
        floor_k = max(1, int(min_top_k))
        for layer_idx, block in mc_blocks:
            ffn = block.ffn
            shrunk = 0
            while shrunk < max_delta:
                cur_k = int(ffn.top_k)
                if cur_k <= floor_k:
                    break
                base_loss = eval_probe_loss(
                    model, probe_batches, device, mc_masks=None
                )
                cand_loss = eval_probe_loss(
                    model,
                    probe_batches,
                    device,
                    mc_masks=None,
                    top_k_overrides={layer_idx: cur_k - 1},
                )
                checks += 1
                delta = float(cand_loss - base_loss)
                if (
                    delta <= float(tau)
                    and (cand_loss - probe_loss_before) <= drift_limit
                ):
                    ffn.top_k = cur_k - 1
                    topk_shrinks += 1
                    shrunk += 1
                    _replay_compensate(
                        model,
                        replay_buffer,
                        device,
                        replay_steps,
                        replay_lr,
                        probe_batches=probe_batches,
                    )
                else:
                    break

    after = model.count_params()
    params_after = int(after.get("total_params", 0))
    active_after = int(after.get("active_params", 0))
    mc_after = list(model.microcolumn_counts())
    topk_after = [int(block.ffn.top_k) for _idx, block in mc_blocks]
    probe_loss_after = eval_probe_loss(model, probe_batches, device, mc_masks=None)

    return {
        "params_before": params_before,
        "params_after": params_after,
        "active_before": active_before,
        "active_after": active_after,
        "mc_before": mc_before,
        "mc_after": mc_after,
        "topk_before": topk_before,
        "topk_after": topk_after,
        "topk_shrinks": topk_shrinks,
        "probe_loss_before": probe_loss_before,
        "probe_loss_after": probe_loss_after,
        "killed": killed,
        "checks": checks,
        "spared": spared,
    }
