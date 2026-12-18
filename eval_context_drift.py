#!/usr/bin/env python3
"""Context-drift evaluation harness: streaming BPB, NIAH, dual-story and NMR.

Runs both locally on CPU (``cpu_micro``) and on a Colab T4 (``colab_t4``).
All long-context evaluation goes through a bounded-memory chunk streaming
engine that is numerically identical to the full-sequence forward pass.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from brain_llm.config import ModelConfig, get_preset  # noqa: E402
from brain_llm.consolidation import (  # noqa: E402
    HippocampalReplayBuffer,
    sleep_consolidate,
)
from brain_llm.data import (  # noqa: E402
    ByteTokenizer,
    ensure_dataset,
    get_batch,
    load_byte_splits,
)
from brain_llm.models import BrainLM  # noqa: E402

DATASET_NAME = "tinystories_valid"
TRAIN_OBJS = ["anchor", "basket", "candle", "dolphin", "emerald", "falcon",
              "garden", "hammer", "island", "jacket", "kettle", "lantern"]
TEST_OBJS = ["pillow", "quartz", "ribbon", "saddle", "temple", "velvet",
             "walnut", "yarrow", "zephyr", "bramble", "cinder", "harbor"]
DUAL_LENGTHS = [256, 1024, 4096, 16384, 65536]
NMR_LENGTH = 8192
N_EVAL_BATCHES = 4
N_PROBE_BATCHES = 4
OOM_TYPES = tuple(
    c for c in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
    ) if isinstance(c, type)
)


# ----------------------------------------------------------------------
# CLI / runtime
# ----------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Brain-LLM context drift evaluation")
    p.add_argument("--preset", choices=["cpu_micro", "colab_t4"], default="cpu_micro")
    p.add_argument("--archs", default="tf,brain_pure,brain_hybrid")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--eval-lengths", default="512,2048,8192,32768,65536,131072,262144")
    p.add_argument("--niah-lengths", default="128,256,512,1024,4096,16384,65536,131072,262144")
    p.add_argument("--niah-trials", type=int, default=12)
    p.add_argument("--save-dir", default="checkpoints_drift")
    p.add_argument("--init-dir", default="")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--synth-prob", type=float, default=0.2)
    p.add_argument("--answer-boost", type=float, default=1.0)
    p.add_argument("--pack-synth", action="store_true")
    p.add_argument("--skip-test1", action="store_true")
    p.add_argument("--skip-test3", action="store_true")
    p.add_argument("--skip-test4", action="store_true")
    p.add_argument("--out-json", default="results/context_drift.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    args.arch_list = [a.strip() for a in str(args.archs).split(",") if a.strip()]
    args.eval_lengths = sorted(int(x) for x in str(args.eval_lengths).split(",") if x.strip())
    args.niah_lengths = sorted(int(x) for x in str(args.niah_lengths).split(",") if x.strip())
    if not args.arch_list:
        raise SystemExit("--archs must not be empty")
    for a in args.arch_list:
        if a not in ("tf", "tf_matched", "brain_pure", "brain_hybrid"):
            raise SystemExit(f"unknown arch {a!r}")
    if not args.eval_lengths or any(L <= 0 for L in args.eval_lengths):
        raise SystemExit("--eval-lengths must be positive ints")
    if not args.niah_lengths or any(L <= 0 for L in args.niah_lengths):
        raise SystemExit("--niah-lengths must be positive ints")
    if args.steps <= 0 or args.batch_size <= 0 or args.seq_len <= 0:
        raise SystemExit("steps/batch-size/seq-len must be positive")
    if not (0.0 <= float(args.synth_prob) <= 1.0):
        raise SystemExit("--synth-prob must be in [0.0, 1.0]")
    if not (float(args.answer_boost) >= 1.0):
        raise SystemExit("--answer-boost must be >= 1.0")
    return args


def setup_runtime() -> Tuple[torch.device, torch.dtype, Dict[str, Any]]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        major, _ = torch.cuda.get_device_capability(idx)
        bf16 = bool(major >= 8 and torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if bf16 else torch.float16
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
        info = {
            "device": "cuda", "device_name": name,
            "dtype": str(dtype).replace("torch.", ""), "amp": True,
            "grad_scaler": dtype == torch.float16, "bf16_supported": bf16,
            "cpu_threads": int(torch.get_num_threads()),
            "cuda_memory_gb": round(torch.cuda.get_device_properties(idx).total_memory / 1024**3, 2),
            "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        }
    else:
        device = torch.device("cpu")
        n_threads = max(1, min(8, os.cpu_count() or 1))
        torch.set_num_threads(n_threads)
        dtype = torch.float32
        info = {
            "device": "cpu", "device_name": "CPU", "dtype": "float32",
            "amp": False, "grad_scaler": False, "bf16_supported": False,
            "cpu_threads": n_threads, "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        }
    return device, dtype, info


def amp_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, dtype: torch.dtype):
    if device.type != "cuda" or dtype != torch.float16:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _is_oom(err: BaseException) -> bool:
    return bool(OOM_TYPES and isinstance(err, OOM_TYPES)) or (
        "out of memory" in str(err).lower()
    )


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    return 0.0


# ----------------------------------------------------------------------
# Chunk streaming engine
# ----------------------------------------------------------------------
def _delta_chunk(layer, x_chunk: torch.Tensor, state: Dict[str, Any],
                 collect_alpha: Optional[Dict[int, Dict[str, Any]]] = None,
                 layer_idx: int = -1) -> Tuple[torch.Tensor, Dict[str, Any]]:
    B, T, D = x_chunk.shape
    H, dk, C = layer.n_heads, layer.d_head, layer.chunk_size
    x_t = x_chunk.transpose(1, 2)
    conv_in = torch.cat([state["conv"].to(dtype=x_t.dtype), x_t], dim=-1)
    h = F.silu(layer.conv(conv_in)).transpose(1, 2)
    new_conv = conv_in[..., -3:]

    qkv_g = layer._fused_linear(h, (layer.q_proj, layer.k_proj, layer.v_proj, layer.g_proj))
    q_out, k_out, v_out, g_out = qkv_g.split(D, dim=-1)
    q = F.normalize(q_out.view(B, T, H, dk).transpose(1, 2), dim=-1, eps=layer.eps)
    k = F.normalize(k_out.view(B, T, H, dk).transpose(1, 2), dim=-1, eps=layer.eps)
    v = v_out.view(B, T, H, dk).transpose(1, 2)
    g = g_out.view(B, T, H, dk).transpose(1, 2)

    ab = layer._fused_linear(h, (layer.alpha_proj, layer.beta_proj))
    alpha_out, beta_out = ab.split(H, dim=-1)
    alpha = torch.sigmoid(alpha_out).transpose(1, 2)
    beta = torch.sigmoid(beta_out).transpose(1, 2)
    if collect_alpha is not None:
        acc = collect_alpha.get(layer_idx)
        if acc is None:
            acc = {
                "alpha": torch.zeros(H, dtype=torch.float32),
                "beta": torch.zeros(H, dtype=torch.float32),
                "tokens": 0,
            }
            collect_alpha[layer_idx] = acc
        with torch.no_grad():
            acc["alpha"] += alpha.detach().float().sum(dim=(0, 2)).cpu()
            acc["beta"] += beta.detach().float().sum(dim=(0, 2)).cpu()
            acc["tokens"] += int(B * T)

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
    eye = torch.ones(C, C, dtype=torch.bool, device=x_chunk.device)
    strict_mask = torch.tril(eye, diagonal=-1).view(1, 1, 1, C, C)
    incl_mask = torch.tril(eye, diagonal=0).view(1, 1, 1, C, C)
    decay_strict = torch.exp(g_diff.masked_fill(~strict_mask, -1e9))
    decay_incl = torch.exp(g_diff.masked_fill(~incl_mask, -1e9))

    kk = k @ k.transpose(-1, -2)
    M = torch.eye(C, dtype=torch.float32, device=x_chunk.device).view(1, 1, 1, C, C)
    M = M + beta.unsqueeze(-1) * decay_strict * kk
    exp_g = torch.exp(g_cum)
    q_scaled_all = exp_g.unsqueeze(-1) * q
    qk_causal_all = (q @ k.transpose(-1, -2)) * decay_incl
    g_last_all = g_cum[..., -1:]
    exp_g_last_all = torch.exp(g_last_all).unsqueeze(-1)
    u_dec_scale_all = torch.exp((g_last_all - g_cum).clamp(max=0.0)).unsqueeze(-1)
    rhs = torch.cat([beta.unsqueeze(-1) * v, (beta * exp_g).unsqueeze(-1) * k], dim=-1)
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    U0, W = sol[..., :dk], sol[..., dk:]

    S = state["S"].to(device=x_chunk.device, dtype=torch.float32)
    outs = []
    for c in range(Nc):
        S_t = S.transpose(-1, -2)
        U_c = U0[:, :, c] - W[:, :, c] @ S_t
        outs.append(q_scaled_all[:, :, c] @ S_t + qk_causal_all[:, :, c] @ U_c)
        S = (exp_g_last_all[:, :, c] * S
             + (U_c * u_dec_scale_all[:, :, c]).transpose(-1, -2) @ k[:, :, c])

    y = torch.cat(outs, dim=2)[:, :, :T]
    y = y.to(x_chunk.dtype).transpose(1, 2)
    y = layer._rmsnorm(y) * F.silu(g.transpose(1, 2))
    out = layer.o_proj(y.reshape(B, T, D))
    return out, {"S": S, "conv": new_conv}


def _attn_chunk(layer, rope, x_chunk: torch.Tensor, state: Dict[str, Any],
                pos_offset: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
    B, T, D = x_chunk.shape
    qkv = layer.qkv_proj(x_chunk)
    q, k, v = qkv.chunk(3, dim=-1)
    q = layer._split_heads(q, B, T)
    k = layer._split_heads(k, B, T)
    v = layer._split_heads(v, B, T)
    q = rope.apply_rotary(q, pos_offset=int(pos_offset))
    k = rope.apply_rotary(k, pos_offset=int(pos_offset))

    prev_k, prev_v = state.get("k"), state.get("v")
    past_len = 0
    if prev_k is not None:
        past_len = int(prev_k.shape[2])
        k = torch.cat([prev_k, k], dim=2)
        v = torch.cat([prev_v, v], dim=2)

    W = layer.window_size
    if W is not None:
        P = past_len
        q_pos = torch.arange(T, device=x_chunk.device) + P
        k_pos = torch.arange(P + T, device=x_chunk.device)
        diff = q_pos[:, None] - k_pos[None, :]
        mask = (diff >= 0) & (diff < int(W))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        if k.shape[2] > int(W):
            k = k[:, :, -int(W):, :]
            v = v[:, :, -int(W):, :]
    else:
        if past_len == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            P = int(pos_offset)
            q_pos = torch.arange(T, device=x_chunk.device) + P
            k_pos = torch.arange(P + T, device=x_chunk.device)
            mask = q_pos[:, None] >= k_pos[None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

    out = out.transpose(1, 2).contiguous().view(B, T, D)
    return layer.o_proj(out), {"k": k, "v": v}


def stream_forward_chunk(model: BrainLM, idx_chunk: torch.Tensor,
                         state: List[Dict[str, Any]], pos_offset: int,
                         collect_alpha: Optional[Dict[int, Dict[str, Any]]] = None,
                         ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Advance one arbitrary-length chunk through the model's recurrent state."""
    B, T = idx_chunk.shape
    x = model.tok_emb(idx_chunk.long())
    new_state: List[Dict[str, Any]] = []
    for i, block in enumerate(model.blocks):
        st = state[i]
        if block.is_attn:
            seq_out, nst = _attn_chunk(block.seq, model.rope, block.norm1(x), st, pos_offset)
        else:
            seq_out, nst = _delta_chunk(block.seq, block.norm1(x), st, collect_alpha, i)
        h = x + block.drop(seq_out)
        if block.is_microcolumn:
            ffn_out = block.ffn(block.norm2(h), None, None)
        else:
            ffn_out = block.ffn(block.norm2(h))
        x = h + block.drop(ffn_out)
        new_state.append(nst)
    x = model.norm_f(x)
    return model.lm_head(x), new_state


def clone_state(state: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        for st in state
    ]


def _default_chunk(model: BrainLM, pos: int) -> int:
    if str(model.arch).startswith("brain"):
        return 4096
    return 1024 if int(pos) <= 16384 else 512


@torch.no_grad()
def stream_eval_sequence(model: BrainLM, seq, device: torch.device,
                         dtype: torch.dtype, chunk_size: Optional[int] = None,
                         capture_positions: Optional[List[int]] = None,
                         compute_loss: bool = True,
                         collect_alpha: Optional[Dict[int, Dict[str, Any]]] = None,
                         init_state: Optional[List[Dict[str, Any]]] = None,
                         pos_start: int = 0,
                         return_state: bool = False) -> Dict[str, Any]:
    """Stream a 1-D byte sequence, capturing logits/loss/alpha stats."""
    if not torch.is_tensor(seq):
        seq = torch.from_numpy(np.array(seq, dtype=np.int64, copy=True))
    seq = seq.to(device=device, dtype=torch.long).reshape(-1)
    T = int(seq.numel())
    state = (init_state if init_state is not None
             else model.init_state(1, device, model.tok_emb.weight.dtype))
    cap_set = set(int(p) for p in (capture_positions or []) if 0 <= int(p) < T)
    captured: Dict[int, torch.Tensor] = {}
    loss_sum, n_loss = 0.0, 0
    t0 = time.perf_counter()
    try:
        pos = 0
        while pos < T:
            ch = int(chunk_size) if chunk_size is not None else _default_chunk(model, pos_start + pos)
            ch = max(1, min(ch, T - pos))
            with amp_context(device, dtype):
                logits, state = stream_forward_chunk(
                    model, seq[pos:pos + ch].unsqueeze(0), state,
                    int(pos_start) + pos, collect_alpha,
                )
            if compute_loss:
                valid = min(ch, T - pos - 1)
                if valid > 0:
                    lg = logits[0, :valid, :].float()
                    tg = seq[pos + 1:pos + 1 + valid]
                    loss_sum += float(F.cross_entropy(lg, tg, reduction="sum").item())
                    n_loss += int(valid)
            if cap_set:
                for rel in range(ch):
                    gp = pos + rel
                    if gp in cap_set:
                        captured[gp] = logits[0, rel].detach().float().cpu()
            pos += ch
    except Exception as err:
        if not _is_oom(err):
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "ok": False, "oom": True, "captured": captured,
            "loss_sum": loss_sum, "n_tokens": n_loss,
            "elapsed_s": time.perf_counter() - t0,
            "peak_mem_mb": _peak_mem_mb(device), "state": None,
        }
    out: Dict[str, Any] = {
        "ok": True, "oom": False, "captured": captured,
        "loss_sum": loss_sum, "n_tokens": n_loss,
        "elapsed_s": time.perf_counter() - t0,
        "peak_mem_mb": _peak_mem_mb(device),
    }
    if compute_loss and n_loss > 0:
        out["bpb"] = loss_sum / (n_loss * math.log(2.0))
    if return_state:
        out["state"] = state
    return out


@torch.no_grad()
def _step_chunk(model: BrainLM, idx: torch.Tensor, state: List[Dict[str, Any]],
                pos: int, device: torch.device, dtype: torch.dtype):
    with amp_context(device, dtype):
        return stream_forward_chunk(model, idx.to(device=device, dtype=torch.long), state, int(pos))


# ----------------------------------------------------------------------
# Startup numerical self-check
# ----------------------------------------------------------------------
def run_self_check() -> Dict[str, float]:
    print("[self-check] stream_forward_chunk(chunk=16) vs model.forward(full)")
    errs: Dict[str, float] = {}
    torch.manual_seed(0)
    idx = torch.randint(0, 256, (2, 48))
    for arch in ("tf", "brain_pure", "brain_hybrid"):
        cfg = ModelConfig(
            arch=arch, vocab_size=256, d_model=32, n_layers=2, n_heads=2,
            d_ff=64, n_microcolumns=4, d_mc=16, top_k=2, window_size=8,
            hybrid_attn_layers=(1,), chunk_size=8, max_seq_len=128, dropout=0.0,
        )
        torch.manual_seed(123)
        model = BrainLM(cfg).eval()
        with torch.no_grad():
            full, _ = model(idx)
            state = model.init_state(2, torch.device("cpu"), torch.float32)
            outs = []
            for s in range(0, 48, 16):
                lg, state = stream_forward_chunk(model, idx[:, s:s + 16], state, s)
                outs.append(lg)
            streamed = torch.cat(outs, dim=1)
            err = float((full - streamed).abs().max().item())
        errs[arch] = err
        print(f"  {arch:<12} max_abs_err={err:.3e}")
        if not (err < 1e-4):
            raise SystemExit(f"self-check failed for {arch}: max_abs_err={err:.3e}")
    print("[self-check] PASS")
    return errs


# ----------------------------------------------------------------------
# Data prep + synthetic memory samples
# ----------------------------------------------------------------------
def _code(rng: np.random.Generator, heldout: bool) -> str:
    """Sample a 4-digit code using a disjoint sum-mod-5 split with uniform digit priors."""
    target_mod = bool(heldout)
    while True:
        digits = rng.integers(0, 10, size=4)
        if (int(digits.sum()) % 5 == 0) == target_mod:
            return "".join(str(int(d)) for d in digits)


def _slice(rng: np.random.Generator, arr: np.ndarray, n: int) -> bytes:
    n = int(n)
    if n <= 0:
        return b""
    a = np.asarray(arr, dtype=np.uint8).reshape(-1)
    if n >= a.shape[0]:
        return np.tile(a, n // a.shape[0] + 1)[:n].tobytes()
    hi = a.shape[0] - n
    s = int(rng.integers(0, hi + 1)) if hi > 0 else 0
    return a[s:s + n].tobytes()


def _make_episode(rng: np.random.Generator, train_arr: np.ndarray,
                  flen: Optional[int], target: int, pack_long: bool,
                  niah_prob: float) -> Tuple[bytes, int]:
    """Construct one NIAH or dual-story QA segment and return (bytes, answer_offset)."""
    if rng.random() < niah_prob:
        code = _code(rng, False)
        head = f" Remember the number {code}. ".encode()
        qpre = b" The number is "
        ans = code.encode()
    else:
        ids = rng.choice(len(TRAIN_OBJS), size=2, replace=False)
        oa, ob = TRAIN_OBJS[int(ids[0])], TRAIN_OBJS[int(ids[1])]
        ca, cb = _code(rng, False), _code(rng, False)
        while cb == ca:
            cb = _code(rng, False)
        to, tc = (oa, ca) if bool(rng.random() < 0.5) else (ob, cb)
        head = f"A: {oa}={ca}. B: {ob}={cb}. ".encode()
        qpre = f"Q: {to}? ".encode()
        ans = tc.encode()
    tail = b".\n"
    if flen is None:
        max_fill = max(0, target - len(head) - len(qpre) - len(ans) - len(tail))
        if pack_long and max_fill >= 64:
            flen = int(rng.integers(min(96, max_fill), max_fill + 1))
        else:
            flen = min(int(rng.integers(32, 341)), max_fill) if max_fill >= 32 else max_fill
    prefix = head + _slice(rng, train_arr, int(flen)) + qpre
    return prefix + ans + tail, len(prefix)


def synth_sample(rng: np.random.Generator, train_arr: np.ndarray, seq_len: int,
                 return_mask: bool = False, pack_curriculum: bool = False,
                 step_frac: float = 1.0):
    target = int(seq_len) + 1
    buf = bytearray()
    ans_spans: List[Tuple[int, int]] = []
    if pack_curriculum:
        if step_frac < 0.30:
            pack_p, hi_cap = 0.80, 64
        elif step_frac < 0.70:
            pack_p, hi_cap = 0.65, 180
        else:
            pack_p, hi_cap = 0.50, 180
    else:
        pack_p, hi_cap = 0.0, 0
    if pack_curriculum and rng.random() < pack_p:
        hi = max(16, min(hi_cap, target // 3))
        while len(buf) < target - 54:
            flen = int(rng.integers(4, hi + 1))
            seg, off = _make_episode(rng, train_arr, flen, target, False, niah_prob=0.65)
            ans_spans.append((len(buf) + off, len(buf) + off + 4))
            buf.extend(seg)
    else:
        seg, off = _make_episode(rng, train_arr, None, target, pack_curriculum, niah_prob=0.6)
        ans_spans.append((off, off + 4))
        buf.extend(seg)
    if len(buf) < target:
        buf.extend(_slice(rng, train_arr, target - len(buf)))
    arr = np.frombuffer(bytes(buf[:target]), dtype=np.uint8).copy()
    if not return_mask:
        return arr
    mask = np.zeros(target, dtype=np.uint8)
    for s, e in ans_spans:
        cs = max(0, min(int(s), target))
        ce = max(cs, min(target, int(e)))
        mask[cs:ce] = 1
    return arr, mask


def prepare_data(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    data_dir = os.path.join(_ROOT, "data")
    path = ensure_dataset(DATASET_NAME, data_dir=data_dir)
    train_arr, val_arr = load_byte_splits(path, max_bytes=None)
    n_val = int(val_arr.shape[0])
    mid = max(1, n_val // 2)
    val_probe = np.ascontiguousarray(val_arr[:mid])
    val_eval = np.ascontiguousarray(val_arr[mid:])
    if val_probe.shape[0] <= args.seq_len + 1 or val_eval.shape[0] <= args.seq_len + 1:
        raise SystemExit(
            f"val split too small for seq_len={args.seq_len}: "
            f"val_probe={val_probe.shape[0]} val_eval={val_eval.shape[0]}"
        )
    probe_rng = np.random.default_rng([args.seed, 101])
    eval_rng = np.random.default_rng([args.seed, 202])
    probe_batches = [get_batch(val_probe, args.batch_size, args.seq_len, device, probe_rng)
                     for _ in range(N_PROBE_BATCHES)]
    eval_batches = [get_batch(val_eval, args.batch_size, args.seq_len, device, eval_rng)
                    for _ in range(N_EVAL_BATCHES)]
    return {
        "path": path, "train": train_arr, "val_probe": val_probe,
        "val_eval": val_eval, "probe_batches": probe_batches,
        "eval_batches": eval_batches,
    }


# ----------------------------------------------------------------------
# Training + checkpoints
# ----------------------------------------------------------------------
def train_model(model: BrainLM, args: argparse.Namespace, train_arr: np.ndarray,
                device: torch.device, dtype: torch.dtype, scaler,
                replay: Optional[HippocampalReplayBuffer]) -> Dict[str, Any]:
    model.train()
    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.05)
    steps = int(args.steps)
    warmup = max(1, int(round(0.05 * steps)))

    min_lr_ratio = 0.05 if getattr(args, "init_dir", "") else 0.0

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, steps - warmup))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng([int(args.seed), 7])
    t0 = time.perf_counter()
    tokens, last_loss = 0, float("nan")
    history = []
    log_every = max(1, steps // 5)
    bs, sl = int(args.batch_size), int(args.seq_len)
    synth_prob = float(args.synth_prob)
    answer_boost = float(args.answer_boost)
    pack_synth = bool(getattr(args, "pack_synth", False))
    for step in range(steps):
        step_frac = float(step) / float(max(1, steps - 1))
        xs = np.empty((bs, sl), dtype=np.int64)
        ys = np.empty((bs, sl), dtype=np.int64)
        weights = np.ones((bs, sl), dtype=np.float32)
        synth_mask = np.zeros((bs, sl), dtype=bool)
        for i in range(bs):
            if rng.random() < synth_prob:
                arr, mask = synth_sample(
                    rng, train_arr, sl, return_mask=True,
                    pack_curriculum=pack_synth, step_frac=step_frac,
                )
                ans = mask[1:sl + 1] > 0
                synth_mask[i] = ans
                weights[i][ans] = answer_boost
            else:
                start = int(rng.integers(0, train_arr.shape[0] - sl - 1))
                arr = train_arr[start:start + sl + 1]
            xs[i] = arr[:sl]
            ys[i] = arr[1:sl + 1]
        x = torch.from_numpy(xs).to(device=device, dtype=torch.long)
        y = torch.from_numpy(ys).to(device=device, dtype=torch.long)
        weights_t = torch.from_numpy(weights).to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with amp_context(device, dtype):
                logits, _ = model(x)
        else:
            logits, _ = model(x)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            y.reshape(-1), reduction="none",
        )
        loss_t = (ce * weights_t.reshape(-1)).sum() / ce.numel()
        if device.type == "cuda":
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss_t).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_t.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        else:
            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        last_loss = float(loss_t.detach().item())
        tokens += bs * sl
        if replay is not None and step % 4 == 0:
            replay.add_batch(x, y, last_loss, max_add=2)
        if step == 0 or step == steps - 1 or (step + 1) % log_every == 0:
            entry: Dict[str, Any] = {"step": step + 1, "loss": last_loss}
            extra = ""
            if bool(synth_mask.any()):
                with torch.no_grad():
                    sel = torch.from_numpy(synth_mask).to(device=device).reshape(-1)
                    synth_loss = float(ce.detach().reshape(-1)[sel].mean().item())
                    preds = logits.detach().reshape(-1, logits.size(-1)).argmax(dim=-1)
                    synth_acc = float((preds[sel] == y.reshape(-1)[sel]).float().mean().item())
                entry["synth_answer_loss"] = synth_loss
                entry["synth_answer_acc"] = synth_acc
                extra = f" synth_loss={synth_loss:.4f} synth_acc={synth_acc:.2f}"
            history.append(entry)
            print(f"    [train] step {step + 1:>4}/{steps} loss={last_loss:.4f} "
                  f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.perf_counter() - t0:.1f}s"
                  f"{extra}", flush=True)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    del optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "steps": steps, "final_loss": float(last_loss), "elapsed_s": float(elapsed),
        "tokens": int(tokens), "tok_per_s": float(tokens / elapsed),
        "history": history, "replay_samples": int(len(replay)) if replay is not None else 0,
    }


def replay_to_dict(buf: Optional[HippocampalReplayBuffer]) -> Optional[Dict[str, Any]]:
    if buf is None:
        return None
    return {
        "capacity": int(buf.capacity),
        "x": [torch.from_numpy(np.asarray(a, dtype=np.uint8)) for a in buf.x],
        "y": [torch.from_numpy(np.asarray(a, dtype=np.uint8)) for a in buf.y],
        "loss": [float(v) for v in buf.loss],
    }


def replay_from_dict(d: Optional[Dict[str, Any]], seed: int) -> Optional[HippocampalReplayBuffer]:
    if not d:
        return None
    buf = HippocampalReplayBuffer(capacity=int(d.get("capacity", 128)), seed=seed)
    buf.x = [t.detach().cpu().numpy().astype(np.uint8) for t in d.get("x", [])]
    buf.y = [t.detach().cpu().numpy().astype(np.uint8) for t in d.get("y", [])]
    buf.loss = [float(v) for v in d.get("loss", [])]
    return buf


@torch.no_grad()
def evaluate_loss(model: BrainLM, batches: List[Tuple[torch.Tensor, torch.Tensor]],
                  device: torch.device, dtype: torch.dtype) -> float:
    model.eval()
    total, count = 0.0, 0
    with amp_context(device, dtype):
        for x, y in batches:
            _, loss = model(x, y)
            total += float(loss.detach().item())
            count += 1
    return float(total / max(count, 1))


# ----------------------------------------------------------------------
# Tests 1-3
# ----------------------------------------------------------------------
@torch.no_grad()
def test1_stream_bpb(model: BrainLM, val_eval: np.ndarray, lengths: List[int],
                     device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    max_len = max(lengths)
    need = max_len + 2
    arr = np.asarray(val_eval, dtype=np.uint8).reshape(-1)
    if arr.shape[0] < need:
        arr = np.tile(arr, need // arr.shape[0] + 1)[:need]
    seq = torch.from_numpy(arr[:need].astype(np.int64)).to(device)
    state = model.init_state(1, device, model.tok_emb.weight.dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    prev, pos, oom = 0, 0, False
    for L in lengths:
        if oom:
            results[str(L)] = {
                "range": [prev, L], "oom": True, "skipped": True,
                "elapsed_s": time.perf_counter() - t0, "peak_mem_mb": _peak_mem_mb(device),
            }
            prev = L
            continue
        seg_loss, seg_n = 0.0, 0
        try:
            while pos < L:
                ch = _default_chunk(model, pos)
                ch = max(1, min(int(ch), int(L) - pos))
                idx = seq[pos:pos + ch].unsqueeze(0)
                with amp_context(device, dtype):
                    logits, state = stream_forward_chunk(model, idx, state, pos)
                valid = min(ch, seq.numel() - pos - 1)
                if valid > 0:
                    lg = logits[0, :valid, :].float()
                    seg_loss += float(F.cross_entropy(
                        lg, seq[pos + 1:pos + 1 + valid], reduction="sum").item())
                    seg_n += int(valid)
                pos += ch
        except Exception as err:
            if not _is_oom(err):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            oom = True
            results[str(L)] = {
                "range": [prev, L], "oom": True, "skipped": False,
                "elapsed_s": time.perf_counter() - t0, "peak_mem_mb": _peak_mem_mb(device),
            }
            prev = L
            continue
        bpb = seg_loss / (seg_n * math.log(2.0)) if seg_n else float("nan")
        results[str(L)] = {
            "range": [prev, L], "bpb": float(bpb), "oom": False,
            "elapsed_s": time.perf_counter() - t0,
            "peak_mem_mb": _peak_mem_mb(device),
        }
        print(f"    [test1] [{prev:>6}..{L:>6}] BPB={bpb:.4f} "
              f"elapsed={time.perf_counter() - t0:.1f}s", flush=True)
        prev = L
    del state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def _greedy_branch(model: BrainLM, state: List[Dict[str, Any]],
                   logit_last: torch.Tensor, device: torch.device,
                   dtype: torch.dtype, pos_start: int) -> List[int]:
    st = clone_state(state)
    logit = logit_last
    preds: List[int] = []
    for i in range(4):
        tok = int(torch.argmax(logit).item())
        preds.append(tok)
        if i < 3:
            lg, st = _step_chunk(
                model, torch.tensor([[tok]], dtype=torch.long), st,
                pos_start + i, device, dtype,
            )
            logit = lg[0, 0].float()
    return preds


def _target_logp_branch(model: BrainLM, state: List[Dict[str, Any]],
                        logit_last: torch.Tensor, target: List[int],
                        device: torch.device, dtype: torch.dtype,
                        pos_start: int) -> List[float]:
    st = clone_state(state)
    idx = torch.tensor([target[:3]], dtype=torch.long)
    lg, _ = _step_chunk(model, idx, st, pos_start, device, dtype)
    all_logits = torch.stack([
        logit_last.detach().float().cpu(), lg[0, 0].detach().float().cpu(),
        lg[0, 1].detach().float().cpu(), lg[0, 2].detach().float().cpu()
    ], dim=0)
    logp = F.log_softmax(all_logits, dim=-1)
    return [float(logp[i, int(target[i])].item()) for i in range(4)]


def test2_niah(model: BrainLM, val_eval: np.ndarray, lengths: List[int],
               trials: int, device: torch.device, dtype: torch.dtype,
               seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng([seed, 303])
    results: Dict[str, Any] = {}
    skip_longer = False
    for L in lengths:
        if skip_longer:
            results[str(L)] = {"oom": True, "skipped": True, "trials": 0}
            continue
        nt = min(int(trials), 3) if int(L) >= 32768 else int(trials)
        em, lp_sum, elapsed = 0, 0.0, 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        peak = 0.0
        oom = False
        for _t in range(nt):
            t_trial = time.perf_counter()
            code = _code(rng, True)
            head = f" Remember the number {code}. ".encode()
            tail = b" The number is "
            flen = max(0, int(L) - len(head) - len(tail))
            prefix = head + _slice(rng, val_eval, flen) + tail
            P = len(prefix)
            res = stream_eval_sequence(
                model, np.frombuffer(prefix, dtype=np.uint8), device, dtype,
                capture_positions=[P - 1], compute_loss=False, return_state=True,
            )
            if not res["ok"]:
                oom = True
                break
            try:
                logit_last = res["captured"][P - 1]
                state = res["state"]
                target = list(code.encode())
                preds = _greedy_branch(model, state, logit_last, device, dtype, P)
                lps = _target_logp_branch(model, state, logit_last, target, device, dtype, P)
            except Exception as err:
                if not _is_oom(err):
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                oom = True
                break
            if preds == target:
                em += 1
            lp_sum += sum(lps) / 4.0
            elapsed += time.perf_counter() - t_trial
            peak = max(peak, _peak_mem_mb(device))
            del res, state, logit_last, preds, lps
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if oom:
            results[str(L)] = {
                "oom": True, "trials": 0, "elapsed_s": elapsed,
                "peak_mem_mb": peak or _peak_mem_mb(device),
            }
            skip_longer = True
            continue
        k = max(nt, 1)
        results[str(L)] = {
            "oom": False, "trials": nt,
            "exact_match_pct": 100.0 * em / k,
            "mean_target_logprob": lp_sum / k,
            "elapsed_s": elapsed, "peak_mem_mb": peak,
        }
        print(f"    [test2] L={L:<7} EM={100.0 * em / k:6.2f}% "
              f"logP={lp_sum / k:+.3f} t={elapsed:.1f}s", flush=True)
    return results


def test3_dual_story(model: BrainLM, val_eval: np.ndarray, lengths: List[int],
                     max_niah: int, trials: int, device: torch.device,
                     dtype: torch.dtype, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng([seed, 404])
    results: Dict[str, Any] = {}
    for L in [int(x) for x in lengths if int(x) <= int(max_niah)]:
        nt = min(int(trials), 3) if L >= 32768 else int(trials)
        hit = cross = 0
        diff_sum, elapsed = 0.0, 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        peak = 0.0
        oom = False
        for _t in range(nt):
            t_trial = time.perf_counter()
            ids = rng.choice(len(TEST_OBJS), size=2, replace=False)
            oa, ob = TEST_OBJS[int(ids[0])], TEST_OBJS[int(ids[1])]
            ca, cb = _code(rng, True), _code(rng, True)
            while cb == ca:
                cb = _code(rng, True)
            head = f"A: {oa}={ca}. B: {ob}={cb}. ".encode()
            qpre = f"Q: {oa}? ".encode()
            flen = max(0, L - len(head) - len(qpre))
            prefix = head + _slice(rng, val_eval, flen) + qpre
            P = len(prefix)
            res = stream_eval_sequence(
                model, np.frombuffer(prefix, dtype=np.uint8), device, dtype,
                capture_positions=[P - 1], compute_loss=False, return_state=True,
            )
            if not res["ok"]:
                oom = True
                break
            try:
                logit_last = res["captured"][P - 1]
                state = res["state"]
                ta, tb = list(ca.encode()), list(cb.encode())
                preds = _greedy_branch(model, state, logit_last, device, dtype, P)
                lp_a = _target_logp_branch(model, state, logit_last, ta, device, dtype, P)
                lp_b = _target_logp_branch(model, state, logit_last, tb, device, dtype, P)
            except Exception as err:
                if not _is_oom(err):
                    raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                oom = True
                break
            hit += int(preds == ta)
            cross += int(preds == tb)
            diff_sum += (sum(lp_a) - sum(lp_b)) / 4.0
            elapsed += time.perf_counter() - t_trial
            peak = max(peak, _peak_mem_mb(device))
            del res, state, logit_last, preds, lp_a, lp_b
            if device.type == "cuda":
                torch.cuda.empty_cache()
        k = max(nt, 1)
        if oom:
            results[str(L)] = {"oom": True, "trials": 0, "elapsed_s": elapsed, "peak_mem_mb": peak}
            continue
        results[str(L)] = {
            "oom": False, "trials": nt,
            "obj_a_hit_pct": 100.0 * hit / k,
            "obj_b_crosstalk_pct": 100.0 * cross / k,
            "mean_logp_diff": diff_sum / k,
            "elapsed_s": elapsed, "peak_mem_mb": peak,
        }
        print(f"    [test3] L={L:<7} hitA={100.0 * hit / k:6.2f}% "
              f"crossB={100.0 * cross / k:6.2f}% dlogP={diff_sum / k:+.3f}",
              flush=True)
    return results


# ----------------------------------------------------------------------
# Test 4: NMR + consolidation
# ----------------------------------------------------------------------
def test4_nmr_consolidation(model: BrainLM, data: Dict[str, Any],
                            replay: Optional[HippocampalReplayBuffer],
                            args: argparse.Namespace, device: torch.device,
                            dtype: torch.dtype) -> Dict[str, Any]:
    out: Dict[str, Any] = {"nmr": None, "consolidation": None}
    delta_layers = [(i, b) for i, b in enumerate(model.blocks) if not b.is_attn]
    if not delta_layers:
        out["nmr"] = {"skipped": "no delta layers"}
    else:
        val = np.asarray(data["val_eval"], dtype=np.uint8).reshape(-1)
        need = NMR_LENGTH
        if val.shape[0] < need:
            val = np.tile(val, need // val.shape[0] + 1)[:need]
        collect: Dict[int, Dict[str, Any]] = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        res = stream_eval_sequence(
            model, val[:need], device, dtype, compute_loss=False, collect_alpha=collect,
        )
        if not res["ok"]:
            out["nmr"] = {"length": NMR_LENGTH, "oom": True,
                          "elapsed_s": res["elapsed_s"], "peak_mem_mb": res["peak_mem_mb"]}
        else:
            layers = []
            tot_long = tot_med = tot_short = 0
            for i, _b in delta_layers:
                acc = collect.get(i)
                if acc is None:
                    continue
                tok = max(1, int(acc["tokens"]))
                a = (acc["alpha"] / tok).tolist()
                be = (acc["beta"] / tok).tolist()
                n_long = sum(1 for x in a if x >= 0.95)
                n_med = sum(1 for x in a if 0.70 <= x < 0.95)
                n_short = sum(1 for x in a if x < 0.70)
                tot_long += n_long
                tot_med += n_med
                tot_short += n_short
                layers.append({
                    "layer": int(i),
                    "alpha_mean_per_head": [round(float(x), 5) for x in a],
                    "beta_mean_per_head": [round(float(x), 5) for x in be],
                    "heads_long": int(n_long), "heads_medium": int(n_med),
                    "heads_short": int(n_short),
                })
            out["nmr"] = {
                "length": NMR_LENGTH, "oom": False, "layers": layers,
                "head_counts": {"long": tot_long, "medium": tot_med, "short": tot_short},
                "elapsed_s": res["elapsed_s"], "peak_mem_mb": res["peak_mem_mb"],
            }
    has_mc = any(bool(b.is_microcolumn) for b in model.blocks)
    if not has_mc:
        out["consolidation"] = {"skipped": "no microcolumn layers"}
        return out
    loss_before = evaluate_loss(model, data["eval_batches"], device, dtype)
    cons = sleep_consolidate(
        model, data["probe_batches"], replay, tau=float(args.tau), device=device,
    )
    loss_after = evaluate_loss(model, data["eval_batches"], device, dtype)
    out["consolidation"] = {
        "val_eval_loss_before": loss_before, "val_eval_loss_after": loss_after,
        "val_eval_loss_delta": loss_after - loss_before,
        "params_before": int(cons["params_before"]),
        "params_after": int(cons["params_after"]),
        "params_shrunk": int(cons["params_before"] - cons["params_after"]),
        "active_before": int(cons["active_before"]),
        "active_after": int(cons["active_after"]),
        "active_shrunk": int(cons["active_before"] - cons["active_after"]),
        "mc_before": cons["mc_before"], "mc_after": cons["mc_after"],
        "topk_before": cons["topk_before"], "topk_after": cons["topk_after"],
        "killed": int(cons["killed"]), "topk_shrinks": int(cons["topk_shrinks"]),
        "probe_loss_before": cons["probe_loss_before"],
        "probe_loss_after": cons["probe_loss_after"],
    }
    return out


# ----------------------------------------------------------------------
# Markdown reporting
# ----------------------------------------------------------------------
def print_tables(arch: str, t1: Dict, t2: Dict, t3: Dict, t4: Dict) -> None:
    print(f"\n### {arch} — Test 1: streaming BPB drift")
    if t1.get("skipped"):
        print(f"- skipped ({t1.get('reason', 'skipped')})")
    else:
        print("| Length | Segment | BPB | Elapsed (s) | Peak GPU (MB) | Status |")
        print("|---:|---|---:|---:|---:|---|")
        for L, r in t1.items():
            if r.get("oom"):
                print(f"| {L} | {r['range'][0]}..{r['range'][1]} | OOM | {r.get('elapsed_s', 0):.1f} | {r.get('peak_mem_mb', 0):.1f} | OOM |")
            else:
                print(f"| {L} | {r['range'][0]}..{r['range'][1]} | {r['bpb']:.4f} | {r['elapsed_s']:.1f} | {r['peak_mem_mb']:.1f} | ok |")
    print(f"\n### {arch} — Test 2: NIAH exact recall")
    print("| Length | Trials | Exact Match % | Mean target logP | Time (s) | Peak GPU (MB) | Status |")
    print("|---:|---:|---:|---:|---:|---:|---|")
    for L, r in t2.items():
        if r.get("oom"):
            print(f"| {L} | {r.get('trials', 0)} | OOM | OOM | {r.get('elapsed_s', 0):.1f} | {r.get('peak_mem_mb', 0):.1f} | OOM |")
        else:
            print(f"| {L} | {r['trials']} | {r['exact_match_pct']:.2f} | {r['mean_target_logprob']:+.4f} | {r['elapsed_s']:.1f} | {r['peak_mem_mb']:.1f} | ok |")
    print(f"\n### {arch} — Test 3: dual-story cross-talk")
    if t3.get("skipped"):
        print(f"- skipped ({t3.get('reason', 'skipped')})")
    else:
        print("| Length | Trials | OBJ_A hit % | OBJ_B cross-talk % | Mean logP(A)-logP(B) | Time (s) | Status |")
        print("|---:|---:|---:|---:|---:|---:|---|")
        for L, r in t3.items():
            if r.get("oom"):
                print(f"| {L} | {r.get('trials', 0)} | OOM | OOM | OOM | {r.get('elapsed_s', 0):.1f} | OOM |")
            else:
                print(f"| {L} | {r['trials']} | {r['obj_a_hit_pct']:.2f} | {r['obj_b_crosstalk_pct']:.2f} | {r['mean_logp_diff']:+.4f} | {r['elapsed_s']:.1f} | ok |")
    print(f"\n### {arch} — Test 4: 8192 Delta NMR + sleep_consolidate")
    if t4.get("skipped"):
        print(f"- skipped ({t4.get('reason', 'skipped')})")
        return
    nmr = t4.get("nmr") or {}
    if nmr.get("skipped"):
        print(f"- NMR: skipped ({nmr['skipped']})")
    elif nmr.get("oom"):
        print(f"- NMR: OOM at {nmr.get('length', NMR_LENGTH)}")
    else:
        print("| Layer | Alpha per head | Beta per head | Long>=0.95 | Med 0.70-0.95 | Short<0.70 |")
        print("|---:|---|---|---:|---:|---:|")
        for row in nmr.get("layers", []):
            a = ", ".join(f"{x:.3f}" for x in row["alpha_mean_per_head"])
            b = ", ".join(f"{x:.3f}" for x in row["beta_mean_per_head"])
            print(f"| {row['layer']} | {a} | {b} | {row['heads_long']} | {row['heads_medium']} | {row['heads_short']} |")
        hc = nmr.get("head_counts", {})
        print(f"\nHead totals: long={hc.get('long', 0)} medium={hc.get('medium', 0)} short={hc.get('short', 0)}")
    cons = t4.get("consolidation") or {}
    if cons.get("skipped"):
        print(f"- Consolidation: skipped ({cons['skipped']})")
    else:
        print("\n| Metric | Before | After | Delta |")
        print("|---|---:|---:|---:|")
        print(f"| val_eval loss | {cons['val_eval_loss_before']:.4f} | {cons['val_eval_loss_after']:.4f} | {cons['val_eval_loss_delta']:+.4f} |")
        print(f"| total params | {cons['params_before']:,} | {cons['params_after']:,} | {-cons['params_shrunk']:+,} |")
        print(f"| active params | {cons['active_before']:,} | {cons['active_after']:,} | {-cons['active_shrunk']:+,} |")
        print(f"| microcolumns | {cons['mc_before']} | {cons['mc_after']} | killed={cons['killed']} |")
        print(f"| top_k | {cons['topk_before']} | {cons['topk_after']} | shrinks={cons['topk_shrinks']} |")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.skip_train and args.init_dir:
        if os.path.abspath(args.init_dir) == os.path.abspath(args.save_dir):
            raise SystemExit(
                "--init-dir and --save-dir must be different directories "
                f"(both resolve to {os.path.abspath(args.save_dir)})"
            )
    device, dtype, runtime_info = setup_runtime()
    self_check = run_self_check()
    print(f"device={runtime_info['device']} dtype={runtime_info['dtype']} "
          f"amp={runtime_info['amp']} grad_scaler={runtime_info['grad_scaler']}")
    print(f"preset={args.preset} archs={args.arch_list} steps={args.steps} "
          f"batch={args.batch_size} seq={args.seq_len} lr={args.lr} tau={args.tau}")
    data = prepare_data(args, device)
    print(f"data train={data['train'].shape[0]} val_probe={data['val_probe'].shape[0]} "
          f"val_eval={data['val_eval'].shape[0]}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    results: Dict[str, Any] = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "preset": args.preset, "archs": args.arch_list,
            "steps": int(args.steps), "batch_size": int(args.batch_size),
            "seq_len": int(args.seq_len), "lr": float(args.lr),
            "tau": float(args.tau), "seed": int(args.seed),
            "eval_lengths": args.eval_lengths, "niah_lengths": args.niah_lengths,
            "niah_trials": int(args.niah_trials),
            "skip_train": bool(args.skip_train),
            "init_dir": str(args.init_dir),
            "synth_prob": float(args.synth_prob),
            "answer_boost": float(args.answer_boost),
            "pack_synth": bool(args.pack_synth),
            "skip_test1": bool(args.skip_test1),
            "skip_test3": bool(args.skip_test3),
            "skip_test4": bool(args.skip_test4),
            "device": runtime_info["device"], "device_name": runtime_info["device_name"],
            "dtype": runtime_info["dtype"], "runtime": runtime_info,
            "dataset": {
                "path": data["path"],
                "train_bytes": int(data["train"].shape[0]),
                "val_probe_bytes": int(data["val_probe"].shape[0]),
                "val_eval_bytes": int(data["val_eval"].shape[0]),
            },
            "self_check_max_abs_err": self_check,
        },
        "archs": {},
    }

    for arch in args.arch_list:
        print(f"\n>>> Arch: {arch}", flush=True)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        ckpt_path = os.path.join(args.save_dir, f"{arch}.pt")
        replay: Optional[HippocampalReplayBuffer] = None
        train_stats: Dict[str, Any] = {}
        if args.skip_train:
            if not os.path.isfile(ckpt_path):
                raise SystemExit(f"--skip-train but checkpoint missing: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ModelConfig(**ckpt["config"])
            model = BrainLM(cfg).to(device)
            model.load_state_dict(ckpt["state_dict"])
            replay = replay_from_dict(ckpt.get("replay_buf"), seed=int(args.seed))
            train_stats = {"loaded_from": ckpt_path}
        else:
            init_path = os.path.join(args.init_dir, f"{arch}.pt") if args.init_dir else None
            if init_path is not None:
                if not os.path.isfile(init_path):
                    raise SystemExit(f"--init-dir checkpoint missing: {init_path}")
                ckpt = torch.load(init_path, map_location=device, weights_only=False)
                if not isinstance(ckpt, dict) or not ckpt.get("config"):
                    raise SystemExit(f"--init-dir checkpoint missing config: {init_path}")
                cfg = ModelConfig(**ckpt["config"])
                if cfg.arch != arch:
                    raise SystemExit(
                        f"checkpoint arch mismatch for {arch}: "
                        f"{init_path} has arch={cfg.arch!r}"
                    )
                if not ckpt.get("state_dict"):
                    raise SystemExit(f"--init-dir checkpoint missing state_dict: {init_path}")
                model = BrainLM(cfg).to(device)
                model.load_state_dict(ckpt["state_dict"], strict=True)
                if arch.startswith("brain"):
                    replay = replay_from_dict(ckpt.get("replay_buf"), seed=int(args.seed))
                    if replay is None:
                        replay = HippocampalReplayBuffer(capacity=128, seed=int(args.seed))
                else:
                    replay = None
            else:
                cfg = get_preset(args.preset, arch)
                model = BrainLM(cfg).to(device)
                is_brain = arch.startswith("brain")
                replay = HippocampalReplayBuffer(capacity=128, seed=int(args.seed)) if is_brain else None
            scaler = make_grad_scaler(device, dtype)
            train_stats = train_model(model, args, data["train"], device, dtype, scaler, replay)
            if init_path is not None:
                train_stats["initialized_from"] = init_path
            torch.save({
                "arch": arch, "config": dict(cfg.__dict__),
                "state_dict": model.state_dict(),
                "replay_buf": replay_to_dict(replay),
            }, ckpt_path)
            del scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()
        params = model.count_params()
        print(f"  config: d_model={cfg.d_model} L={cfg.n_layers} H={cfg.n_heads} "
              f"d_ff={cfg.d_ff} chunk={cfg.chunk_size} window={cfg.window_size}")
        print(f"  params: total={params['total_params']:,} active={params['active_params']:,} "
              f"mc={model.microcolumn_counts()}")

        if args.skip_test1:
            t1 = {"skipped": True, "reason": "--skip-test1"}
            print("[test1] skipped (--skip-test1)", flush=True)
        else:
            t1 = test1_stream_bpb(model, data["val_eval"], args.eval_lengths, device, dtype)
        t2 = test2_niah(model, data["val_eval"], args.niah_lengths,
                        args.niah_trials, device, dtype, args.seed)
        if args.skip_test3:
            t3 = {"skipped": True, "reason": "--skip-test3"}
            print("[test3] skipped (--skip-test3)", flush=True)
        else:
            t3 = test3_dual_story(model, data["val_eval"], DUAL_LENGTHS,
                                  max(args.niah_lengths), args.niah_trials,
                                  device, dtype, args.seed)
        if args.skip_test4:
            t4 = {"skipped": True, "reason": "--skip-test4",
                  "nmr": None, "consolidation": None}
            print("[test4] skipped (--skip-test4)", flush=True)
        else:
            t4 = test4_nmr_consolidation(model, data, replay, args, device, dtype)
        print_tables(arch, t1, t2, t3, t4)
        results["archs"][arch] = {
            "config": dict(cfg.__dict__),
            "params": {"total_params": int(params["total_params"]),
                       "active_params": int(params["active_params"])},
            "training": train_stats,
            "test1_stream_bpb": t1,
            "test2_niah": t2,
            "test3_dual_story": t3,
            "test4_nmr_consolidation": t4,
        }
        partial_path = args.out_json + ".partial"
        os.makedirs(os.path.dirname(os.path.abspath(partial_path)), exist_ok=True)
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        del model, replay
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    if os.path.exists(args.out_json + ".partial"):
        os.remove(args.out_json + ".partial")
    print(f"\nSaved JSON: {args.out_json}")
    print(f"Saved checkpoints: {args.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
