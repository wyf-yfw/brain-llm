#!/usr/bin/env python3
"""Brain-LLM training, consolidation and decode benchmarking harness.

One code path runs both locally on CPU (``--preset cpu_micro``) and on a
Colab T4 GPU (``--preset colab_t4``): device, AMP dtype and thread counts are
auto-detected.  The harness compares four architectures end to end:

* ``tf``           -- classical causal transformer baseline
* ``tf_matched``   -- dense Llama (CausalSelfAttention + SwiGLU) whose total
                      parameter count is matched to ``brain_pure`` (< 5%)
* ``brain_pure``   -- delta-rule hippocampal mixer + elastic microcolumn FFN
* ``brain_hybrid`` -- sliding-window attention on a few layers, delta elsewhere

Data hygiene: ``load_byte_splits`` returns train/val; ``val`` is then halved
into ``val_probe`` (only used to score the R4 apoptosis guardrail candidates)
and a fully independent ``val_eval`` (final unbiased evaluation set).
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from brain_llm.config import get_preset  # noqa: E402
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
from brain_llm.layers import CausalSelfAttention  # noqa: E402
from brain_llm.models import BrainLM  # noqa: E402

DATASET_NAME = "tinystories_valid"
PROMPT = "Once upon a time, a little "
SAMPLE_BYTES = 120
EVAL_BATCHES = 8
PROBE_BATCHES = 8
ACTIVATE_STEPS = 4
WARMUP_STEPS = 5

_PRESET_DEFAULTS = {
    "cpu_micro": {"steps": 400, "batch_size": 16, "seq_len": 256, "max_bytes": 6_000_000},
    "colab_t4": {"steps": 2000, "batch_size": 24, "seq_len": 512, "max_bytes": 0},
}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Brain-LLM training + consolidation + decode benchmark harness"
    )
    parser.add_argument("--preset", choices=["cpu_micro", "colab_t4"], default="cpu_micro")
    parser.add_argument("--archs", default="tf,tf_matched,brain_pure,brain_hybrid")
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-bytes", type=int, default=None)
    parser.add_argument("--bench-lengths", default="512,2048,4096")
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-consolidate", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    defaults = _PRESET_DEFAULTS[args.preset]
    if args.steps is None:
        args.steps = int(defaults["steps"])
    if args.batch_size is None:
        args.batch_size = int(defaults["batch_size"])
    if args.seq_len is None:
        args.seq_len = int(defaults["seq_len"])
    if args.max_bytes is None:
        args.max_bytes = int(defaults["max_bytes"])

    args.arch_list = [a.strip() for a in str(args.archs).split(",") if a.strip()]
    args.bench_lengths = [int(x) for x in str(args.bench_lengths).split(",") if x.strip()]
    if args.out_json is None:
        args.out_json = f"results/{args.preset}_benchmark.json"

    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.decode_tokens <= 0:
        raise SystemExit("--decode-tokens must be positive")
    if not args.bench_lengths or any(L <= 0 for L in args.bench_lengths):
        raise SystemExit("--bench-lengths must be a non-empty list of positive ints")
    if not args.arch_list:
        raise SystemExit("--archs must not be empty")
    for a in args.arch_list:
        if a not in ("tf", "tf_matched", "brain_pure", "brain_hybrid"):
            raise SystemExit(f"unknown arch {a!r}")
    return args


# ----------------------------------------------------------------------
# Runtime / precision setup
# ----------------------------------------------------------------------
def setup_runtime() -> Tuple[torch.device, torch.dtype, Dict[str, Any]]:
    """Auto-detect CPU vs CUDA and pick the matching inference/compute dtype."""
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
            "device": "cuda",
            "device_name": name,
            "dtype": str(dtype).replace("torch.", ""),
            "amp": True,
            "grad_scaler": dtype == torch.float16,
            "bf16_supported": bf16,
            "cpu_threads": int(torch.get_num_threads()),
            "cuda_memory_gb": round(
                torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3), 2
            ),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        }
    else:
        device = torch.device("cpu")
        n_threads = max(1, min(8, os.cpu_count() or 1))
        torch.set_num_threads(n_threads)
        dtype = torch.float32
        info = {
            "device": "cpu",
            "device_name": "CPU",
            "dtype": "float32",
            "amp": False,
            "grad_scaler": False,
            "bf16_supported": False,
            "cpu_threads": n_threads,
            "cpu_count": os.cpu_count() or 1,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        }
    return device, dtype, info


def amp_context(device: torch.device, dtype: torch.dtype):
    """Context manager for autocast on CUDA (no-op on CPU / fp32)."""
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, dtype: torch.dtype):
    """GradScaler is only needed for fp16 (bf16 has fp32-like dynamic range)."""
    if device.type != "cuda" or dtype != torch.float16:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (TypeError, AttributeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=True)


# ----------------------------------------------------------------------
# Data prep (leak-free split)
# ----------------------------------------------------------------------
def prepare_data(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    data_dir = os.path.join(_ROOT, "data")
    path = ensure_dataset(DATASET_NAME, data_dir=data_dir)
    max_bytes = None if int(args.max_bytes) <= 0 else int(args.max_bytes)
    train_arr, val_arr = load_byte_splits(path, max_bytes=max_bytes)

    # Halve the validation split: val_probe scores R4 apoptosis candidates only;
    # val_eval is the (never-touched) final unbiased test set.
    n_val = int(val_arr.shape[0])
    mid = max(1, n_val // 2)
    val_probe = np.ascontiguousarray(val_arr[:mid])
    val_eval = np.ascontiguousarray(val_arr[mid:])
    if val_probe.shape[0] <= args.seq_len + 1 or val_eval.shape[0] <= args.seq_len + 1:
        raise SystemExit(
            f"Validation split too small for seq_len={args.seq_len}: "
            f"val_probe={val_probe.shape[0]}, val_eval={val_eval.shape[0]}"
        )

    probe_rng = np.random.default_rng([args.seed, 101])
    eval_rng = np.random.default_rng([args.seed, 202])
    probe_batches = [
        get_batch(val_probe, args.batch_size, args.seq_len, device, probe_rng)
        for _ in range(PROBE_BATCHES)
    ]
    eval_batches = [
        get_batch(val_eval, args.batch_size, args.seq_len, device, eval_rng)
        for _ in range(EVAL_BATCHES)
    ]
    return {
        "path": path,
        "train": train_arr,
        "val_probe": val_probe,
        "val_eval": val_eval,
        "probe_batches": probe_batches,
        "eval_batches": eval_batches,
        "max_bytes_used": None if max_bytes is None else int(max_bytes),
    }


# ----------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------
def loss_metrics(loss: float) -> Dict[str, float]:
    loss = float(loss)
    return {
        "loss": loss,
        "ppl": float(math.exp(min(loss, 50.0))),
        "bpb": float(loss / math.log(2.0)),
    }


@torch.no_grad()
def evaluate_loss(
    model: BrainLM,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with amp_context(device, dtype):
        for x, y in batches:
            _, loss = model(x, y)
            if loss is None:
                continue
            total += float(loss.detach().item())
            count += 1
    return float(total / max(count, 1))


@torch.no_grad()
def generate_sample(
    model: BrainLM,
    tokenizer: ByteTokenizer,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    max_new_tokens: int = SAMPLE_BYTES,
) -> Dict[str, Any]:
    model.eval()
    prompt_ids = tokenizer.encode(PROMPT)
    prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    torch.manual_seed(int(seed))
    with amp_context(device, dtype):
        out = model.generate(
            prompt_t,
            max_new_tokens=int(max_new_tokens),
            temperature=0.8,
            top_k=40,
        )
    ids = out[0].detach().cpu().tolist()
    cont = ids[len(prompt_ids) :]
    return {
        "prompt": PROMPT,
        "text": tokenizer.decode(ids),
        "continuation": tokenizer.decode(cont),
        "new_bytes": int(len(cont)),
    }


# ----------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------
def train_model(
    model: BrainLM,
    args: argparse.Namespace,
    train_arr: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    scaler,
    is_brain: bool,
) -> Tuple[HippocampalReplayBuffer, Dict[str, Any]]:
    model.train()
    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.05)
    steps = int(args.steps)
    warmup = max(1, int(round(0.05 * steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, steps - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)
    replay = (
        HippocampalReplayBuffer(capacity=128, seed=int(args.seed)) if is_brain else None
    )
    rng = np.random.default_rng([int(args.seed), 7])

    history: List[Dict[str, float]] = []
    log_every = max(1, steps // 8)
    tokens = 0
    t0 = time.perf_counter()
    last_loss = float("nan")
    on_cuda = device.type == "cuda"
    ctx = amp_context(device, dtype)

    for step in range(steps):
        x, y = get_batch(train_arr, args.batch_size, args.seq_len, device, rng)
        optimizer.zero_grad(set_to_none=True)
        if on_cuda:
            with ctx:
                _, loss_t = model(x, y)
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
            _, loss_t = model(x, y)
            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        loss_val = float(loss_t.detach().item())
        last_loss = loss_val
        tokens += int(args.batch_size) * int(args.seq_len)

        # Every 4 steps, copy a couple of experiences into the replay buffer.
        if replay is not None and step % 4 == 0:
            replay.add_batch(x, y, loss_val, max_add=2)

        if step == 0 or step == steps - 1 or (step + 1) % log_every == 0:
            history.append({"step": step + 1, "loss": loss_val})
            print(
                f"    [train] step {step + 1:>4}/{steps} "
                f"loss={loss_val:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    elapsed = max(time.perf_counter() - t0, 1e-9)
    stats = {
        "steps": steps,
        "final_loss": float(last_loss),
        "elapsed_s": float(elapsed),
        "tokens": int(tokens),
        "tok_per_s": float(tokens / elapsed),
        "history": history,
        "warmup_steps": warmup,
        "weight_decay": 0.05,
        "grad_clip": 1.0,
        "replay_samples": int(len(replay)) if replay is not None else 0,
    }
    return replay, stats


# ----------------------------------------------------------------------
# Long-context decode benchmark (speed + physical state memory)
# ----------------------------------------------------------------------
@torch.no_grad()
def _build_state_at_depth(
    model: BrainLM,
    length: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 1234,
) -> Any:
    """Build a legal inference state sitting at context depth ``length``.

    * attention layers: real KV tensors of shape (1, H, L, d_k) -- or
      (1, H, min(L, window_size), d_k) for sliding-window layers;
    * delta layers: initialised recurrent state, then activated by a few real
      ``forward_step`` calls so S / conv buffers are populated.
    """
    batch = 1
    state = model.init_state(batch, device, dtype)
    hidden = int(model.config.d_model)

    for i, block in enumerate(model.blocks):
        seq = block.seq
        if isinstance(seq, CausalSelfAttention):
            heads, head_dim = int(seq.n_heads), int(seq.head_dim)
            depth = (
                int(length)
                if seq.window_size is None
                else min(int(length), int(seq.window_size))
            )
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * i + int(length))
            k = torch.randn(batch, heads, depth, head_dim, generator=gen)
            v = torch.randn(batch, heads, depth, head_dim, generator=gen)
            state[i] = {
                "k": k.to(device=device, dtype=dtype).contiguous(),
                "v": v.to(device=device, dtype=dtype).contiguous(),
            }
        else:
            # Delta layer: keep its constant-size recurrent state and run a
            # handful of real steps to populate conv + S.
            st = seq.init_state(batch, device, dtype)
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7 * i + int(length))
            with amp_context(device, dtype):
                for s in range(ACTIVATE_STEPS):
                    pos = max(0, int(length) - ACTIVATE_STEPS + s)
                    x = torch.randn(batch, 1, hidden, generator=gen).to(
                        device=device, dtype=dtype
                    )
                    _, st = seq.forward_step(x, st, pos)
            state[i] = st
    return state


@torch.no_grad()
def benchmark_decode(
    model: BrainLM,
    lengths: List[int],
    decode_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 1234,
) -> Dict[str, Dict[str, float]]:
    """Measure decode tok/s and physical state memory at each context length."""
    model.eval()
    dev = torch.device(device)
    vocab = int(model.config.vocab_size)
    ctx = amp_context(dev, dtype)
    results: Dict[str, Dict[str, float]] = {}

    for length in lengths:
        L = int(length)
        need = L + int(decode_tokens) + 8
        try:
            model.rope._ensure_cache(need)  # pre-grow RoPE cache outside timing
        except Exception:
            pass

        # ---- warmup on a throw-away state ----------------------------
        warm_state = _build_state_at_depth(model, L, dev, dtype, seed)
        tok = torch.randint(
            0, vocab, (1,), generator=torch.Generator().manual_seed(int(seed) + L)
        ).to(device=dev)
        with ctx:
            for s in range(WARMUP_STEPS):
                logits, warm_state = model.forward_step(tok, warm_state, L + s)
                tok = logits[:, -1, :].argmax(dim=-1)
        del warm_state

        # ---- timed decode from a fresh depth-L state -----------------
        state = _build_state_at_depth(model, L, dev, dtype, seed)
        state_mem_kb = float(model.state_memory_bytes(state)) / 1024.0
        tok = torch.randint(
            0, vocab, (1,), generator=torch.Generator().manual_seed(int(seed) + L)
        ).to(device=dev)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with ctx:
            for s in range(int(decode_tokens)):
                logits, state = model.forward_step(tok, state, L + s)
                tok = logits[:, -1, :].argmax(dim=-1)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)

        results[str(L)] = {
            "context_length": L,
            "decode_tokens": int(decode_tokens),
            "elapsed_s": float(elapsed),
            "decode_tok_s": float(int(decode_tokens) / elapsed),
            "ms_per_token": float(1000.0 * elapsed / max(1, int(decode_tokens))),
            "state_mem_kb": state_mem_kb,
        }
        del state
    return results


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def print_markdown_summary(results: Dict[str, Any]) -> None:
    arch_res = results["archs"]
    print("\n### Training / Evaluation Summary\n")
    print(
        "| Arch | Params (M) | Active (M) | Train Loss | Val Loss | PPL | BPB | "
        "Post-Consol Loss | Delta Loss | Param Shrink | Active Shrink | "
        "MC before -> after | top_k before -> after |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arch, r in arch_res.items():
        params = r.get("params", {})
        total_m = params.get("total_params", 0) / 1e6
        active_m = params.get("active_params", 0) / 1e6
        eb = r.get("eval_before", {})
        tr = r.get("train", {})
        cons = r.get("consolidation")
        ea = r.get("eval_after")
        if cons and ea:
            post = _fmt(ea["loss"])
            delta = _fmt(ea["loss"] - eb.get("loss", 0.0), 4)
            shrink = f"{100.0 * cons.get('param_shrink_rate', 0.0):.2f}%"
            active_shrink = f"{100.0 * cons.get('active_shrink_rate', 0.0):.2f}%"
            mc = f"{cons.get('mc_before')} -> {cons.get('mc_after')}"
            topk = f"{cons.get('topk_before')} -> {cons.get('topk_after')}"
        else:
            post, delta, shrink, active_shrink, mc, topk = "-", "-", "-", "-", "-", "-"
        print(
            f"| {arch} | {total_m:.2f} | {active_m:.2f} | "
            f"{_fmt(tr.get('final_loss'))} | {_fmt(eb.get('loss'))} | "
            f"{_fmt(eb.get('ppl'), 2)} | {_fmt(eb.get('bpb'))} | "
            f"{post} | {delta} | {shrink} | {active_shrink} | {mc} | {topk} |"
        )

    print("\n### Long-Context Decode Speed & State Memory\n")
    print(
        "| Arch | Context Len | Decode tok/s | State KB | Post-Consol tok/s | "
        "Speedup | Post-Consol State KB |"
    )
    print("|---|---|---|---|---|---|---|")
    lengths = results["meta"]["bench_lengths"]
    for arch, r in arch_res.items():
        before = r.get("decode_before", {}) or {}
        after = r.get("decode_after", {}) or {}
        for L in lengths:
            key = str(L)
            b = before.get(key, {})
            a = after.get(key, {})
            tok_b = b.get("decode_tok_s")
            tok_a = a.get("decode_tok_s")
            speedup = (
                f"{tok_a / tok_b:.2f}x"
                if tok_b and tok_a and b.get("decode_tokens") == a.get("decode_tokens")
                else "-"
            )
            print(
                f"| {arch} | {L} | {_fmt(tok_b, 2)} | {_fmt(b.get('state_mem_kb'), 1)} | "
                f"{_fmt(tok_a, 2)} | {speedup} | {_fmt(a.get('state_mem_kb'), 1)} |"
            )

    print("\n### Generated Samples (120 new bytes)\n")
    for arch, r in arch_res.items():
        sample = r.get("sample") or {}
        cont = (sample.get("continuation") or "").replace("\n", "\\n")
        print(f"- **{arch}**: `{sample.get('prompt', PROMPT)}{cont}`")


def save_json(results: Dict[str, Any], out_path: str) -> str:
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return out_abs


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    device, dtype, runtime_info = setup_runtime()

    print("=" * 72)
    print("Brain-LLM benchmark harness")
    print("=" * 72)
    print(f"device      : {runtime_info['device']} ({runtime_info['device_name']})")
    print(f"dtype       : {runtime_info['dtype']}  amp={runtime_info['amp']} "
          f"grad_scaler={runtime_info['grad_scaler']}")
    print(f"cpu_threads : {runtime_info['cpu_threads']}")
    print(f"torch       : {runtime_info['torch_version']} (cuda {runtime_info['torch_cuda_version']})")
    print(f"preset      : {args.preset}  archs={args.arch_list}")
    print(f"steps={args.steps} batch_size={args.batch_size} seq_len={args.seq_len} "
          f"lr={args.lr} tau={args.tau} max_bytes={args.max_bytes} seed={args.seed}")
    print(f"bench_lengths={args.bench_lengths} decode_tokens={args.decode_tokens} "
          f"consolidate={not args.no_consolidate}")

    data = prepare_data(args, device)
    print(
        f"data        : {data['path']}  train={data['train'].shape[0]} bytes  "
        f"val_probe={data['val_probe'].shape[0]}  val_eval={data['val_eval'].shape[0]}"
    )
    print("-" * 72, flush=True)

    tokenizer = ByteTokenizer()
    results: Dict[str, Any] = {
        "meta": {
            "preset": args.preset,
            "archs": args.arch_list,
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seq_len": int(args.seq_len),
            "lr": float(args.lr),
            "max_bytes": int(args.max_bytes),
            "bench_lengths": [int(x) for x in args.bench_lengths],
            "decode_tokens": int(args.decode_tokens),
            "seed": int(args.seed),
            "consolidate": not args.no_consolidate,
            "tau": float(args.tau),
            "adapt_top_k": True,
            "device": runtime_info["device"],
            "device_name": runtime_info["device_name"],
            "dtype": runtime_info["dtype"],
            "runtime": runtime_info,
            "dataset": {
                "path": data["path"],
                "train_bytes": int(data["train"].shape[0]),
                "val_probe_bytes": int(data["val_probe"].shape[0]),
                "val_eval_bytes": int(data["val_eval"].shape[0]),
                "eval_batches": EVAL_BATCHES,
                "probe_batches": PROBE_BATCHES,
            },
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "out_json": args.out_json,
        },
        "archs": {},
    }

    total_t0 = time.perf_counter()
    for arch in args.arch_list:
        print(f"\n>>> Arch: {arch}", flush=True)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        cfg = get_preset(args.preset, arch)
        model = BrainLM(cfg).to(device)
        scaler = make_grad_scaler(device, dtype)
        is_brain = arch.startswith("brain")
        params = model.count_params()
        print(
            f"  config: d_model={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads} "
            f"d_ff={cfg.d_ff} mc={cfg.n_microcolumns} d_mc={cfg.d_mc} top_k={cfg.top_k} "
            f"window={cfg.window_size} chunk={cfg.chunk_size}"
        )
        print(
            f"  params: total={params['total_params']:,} active={params['active_params']:,} "
            f"microcolumns={model.microcolumn_counts()}",
            flush=True,
        )

        # ---- training ------------------------------------------------
        replay, train_stats = train_model(
            model, args, data["train"], device, dtype, scaler, is_brain
        )

        # ---- unbiased evaluation on val_eval -------------------------
        loss_before = evaluate_loss(model, data["eval_batches"], device, dtype)
        eval_before = loss_metrics(loss_before)
        sample = generate_sample(model, tokenizer, device, dtype, seed=args.seed)
        print(
            f"  [eval] val_eval loss={eval_before['loss']:.4f} "
            f"ppl={eval_before['ppl']:.2f} bpb={eval_before['bpb']:.4f}",
            flush=True,
        )

        # ---- decode benchmark (before consolidation) -----------------
        decode_before = benchmark_decode(
            model, args.bench_lengths, args.decode_tokens, device, dtype, seed=args.seed
        )
        for L in args.bench_lengths:
            b = decode_before[str(L)]
            print(
                f"  [decode pre ] L={L:<5} tok/s={b['decode_tok_s']:>9.2f} "
                f"state={b['state_mem_kb']:.1f} KB",
                flush=True,
            )

        # ---- R4 two-stage apoptosis guardrail (brain_* only) ---------
        consolidation: Optional[Dict[str, Any]] = None
        eval_after: Optional[Dict[str, float]] = None
        decode_after: Optional[Dict[str, Any]] = None
        if is_brain and not args.no_consolidate:
            t_c = time.perf_counter()
            cons_raw = sleep_consolidate(
                model,
                data["probe_batches"],
                replay_buffer=replay,
                tau=float(args.tau),
                cap_per_layer=2,
                cand_k=4,
                replay_steps=8,
                replay_lr=float(args.lr) * 0.15,
                device=device,
                adapt_top_k=True,
                min_top_k_delta=2,
            )
            cons_elapsed = time.perf_counter() - t_c
            params_before = int(cons_raw["params_before"])
            params_after = int(cons_raw["params_after"])
            active_before = int(cons_raw["active_before"])
            active_after = int(cons_raw["active_after"])
            consolidation = dict(cons_raw)
            consolidation.update(
                {
                    "elapsed_s": float(cons_elapsed),
                    "tau": float(args.tau),
                    "cap_per_layer": 2,
                    "cand_k": 4,
                    "replay_steps": 8,
                    "replay_lr": float(args.lr) * 0.15,
                    "adapt_top_k": True,
                    "min_top_k_delta": 2,
                    "param_shrink_rate": (
                        1.0 - params_after / params_before if params_before else 0.0
                    ),
                    "active_shrink_rate": (
                        1.0 - active_after / active_before if active_before else 0.0
                    ),
                }
            )
            print(
                f"  [consol] killed={consolidation['killed']} "
                f"checks={consolidation['checks']} spared={consolidation['spared']} "
                f"mc {consolidation['mc_before']} -> {consolidation['mc_after']} "
                f"top_k {consolidation['topk_before']} -> {consolidation['topk_after']} "
                f"params {params_before:,} -> {params_after:,} "
                f"(shrink {100.0 * consolidation['param_shrink_rate']:.2f}%) "
                f"active {active_before:,} -> {active_after:,} "
                f"(shrink {100.0 * consolidation['active_shrink_rate']:.2f}%) "
                f"elapsed={cons_elapsed:.2f}s",
                flush=True,
            )

            loss_after = evaluate_loss(model, data["eval_batches"], device, dtype)
            eval_after = loss_metrics(loss_after)
            decode_after = benchmark_decode(
                model, args.bench_lengths, args.decode_tokens, device, dtype, seed=args.seed
            )
            print(
                f"  [eval post] val_eval loss={eval_after['loss']:.4f} "
                f"ppl={eval_after['ppl']:.2f} bpb={eval_after['bpb']:.4f} "
                f"(delta={eval_after['loss'] - eval_before['loss']:+.4f})",
                flush=True,
            )
            for L in args.bench_lengths:
                b = decode_before[str(L)]
                a = decode_after[str(L)]
                ratio = a["decode_tok_s"] / max(b["decode_tok_s"], 1e-9)
                print(
                    f"  [decode post] L={L:<5} tok/s={a['decode_tok_s']:>9.2f} "
                    f"({ratio:.2f}x) state={a['state_mem_kb']:.1f} KB",
                    flush=True,
                )
        elif is_brain and args.no_consolidate:
            print("  [consol] skipped (--no-consolidate)")

        results["archs"][arch] = {
            "config": cfg.__dict__,
            "params": params,
            "microcolumns": model.microcolumn_counts(),
            "train": train_stats,
            "eval_before": eval_before,
            "sample": sample,
            "decode_before": decode_before,
            "consolidation": consolidation,
            "eval_after": eval_after,
            "decode_after": decode_after,
        }

    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - total_t0)

    print("\n" + "=" * 72)
    print_markdown_summary(results)
    print("=" * 72)

    out_abs = save_json(results, args.out_json)
    print(f"\nSaved full JSON -> {out_abs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
