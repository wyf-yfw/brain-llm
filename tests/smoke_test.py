#!/usr/bin/env python3
"""End-to-end smoke test for the Brain-LLM benchmark deliverable.

Checks, in well under 10 seconds when the machine is idle:

* ``layers``       -- RMSNorm / RoPE / CausalSelfAttention / SwiGLU, and the
                     full-sequence vs incremental (forward_step) equivalence
* ``delta``        -- chunk-parallel WY forward vs token-by-token recursion
* ``microcolumn``  -- elastic bank routing, grow / prune, single-token path
* ``fp16``         -- float16 safety: masked routing + softmax never overflow
* ``tf_matched``   -- dense Llama baseline total_params within 5% of brain_pure
* ``models``       -- tf / tf_matched / brain_pure / brain_hybrid equivalence,
                     O(1) state memory for brain_*, O(L) KV state for tf
* ``consolidation``-- grow + sleep_consolidate physically shrinks parameters
                     and contracts ``top_k`` adaptively
* ``train_benchmark.py`` -- full CLI run with the cpu_micro smoke settings
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from typing import Callable, List, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from brain_llm.config import ModelConfig, get_preset  # noqa: E402
from brain_llm.consolidation import HippocampalReplayBuffer, sleep_consolidate  # noqa: E402
from brain_llm.delta import HippocampalDeltaLayer  # noqa: E402
from brain_llm.layers import (  # noqa: E402
    CausalSelfAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from brain_llm.microcolumn import ElasticMicrocolumnBank  # noqa: E402
from brain_llm.models import BrainLM  # noqa: E402

TOL = 1e-4
CPU = torch.device("cpu")
SMOKE_JSON = "/tmp/brain_smoke.json"


def tiny_config(arch: str) -> ModelConfig:
    return ModelConfig(
        arch=arch,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        n_microcolumns=8,
        d_mc=16,
        top_k=2,
        window_size=16,
        hybrid_attn_layers=(1,),
        chunk_size=8,
        max_seq_len=512,
        dropout=0.0,
    )


def max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


# ----------------------------------------------------------------------
# 1. layers
# ----------------------------------------------------------------------
def test_layers() -> str:
    torch.manual_seed(0)
    dim, heads = 32, 4
    rope = RotaryEmbedding(dim // heads, init_max_len=128)

    # RMSNorm: output RMS should be ~1 with unit weight.
    norm = RMSNorm(dim)
    x = torch.randn(2, 5, dim)
    y = norm(x)
    rms = y.pow(2).mean(dim=-1)
    assert y.shape == x.shape
    assert float((rms.detach() - 1.0).abs().max()) < 1e-4, "RMSNorm output not unit-RMS"

    # Rotary: shape + norm preservation + position sensitivity.
    q = torch.randn(2, heads, 6, dim // heads)
    q0 = rope.apply_rotary(q, pos_offset=0)
    q5 = rope.apply_rotary(q, pos_offset=5)
    assert q0.shape == q.shape
    assert max_err(q0.norm(dim=-1), q.norm(dim=-1)) < 1e-4, "RoPE changed norm"
    assert max_err(q0, q5) > 1e-3, "RoPE ignores position"
    assert max_err(rope.apply_rotary(q, pos_offset=0), q0) == 0.0

    # CausalSelfAttention (full + windowed): forward == stepwise forward_step.
    for window in (None, 4):
        torch.manual_seed(1)
        attn = CausalSelfAttention(dim, heads, window_size=window).eval()
        xs = torch.randn(2, 10, dim)
        with torch.no_grad():
            full = attn(xs, rope)
            state = attn.init_state(2, CPU, torch.float32)
            outs: List[torch.Tensor] = []
            for t in range(xs.shape[1]):
                o, state = attn.forward_step(xs[:, t : t + 1], rope, state, t)
                outs.append(o)
            step = torch.cat(outs, dim=1)
        err = max_err(full, step)
        assert err < TOL, f"CausalSelfAttention(window={window}) mismatch: {err}"
        if window is not None:
            assert state["k"].shape[2] <= window, "windowed KV cache not capped"

    # SwiGLU shape.
    ffn = SwiGLU(dim, 64)
    assert ffn(xs).shape == xs.shape
    return f"attention full/step err<{TOL:.0e}, rope/rmsnorm/swiglu ok"


# ----------------------------------------------------------------------
# 2. delta layer
# ----------------------------------------------------------------------
def test_delta() -> str:
    torch.manual_seed(2)
    layer = HippocampalDeltaLayer(32, 2, chunk_size=8).eval()
    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        full = layer(x)
        state = layer.init_state(2, CPU, torch.float32)
        assert state["S"].shape == (2, 2, 16, 16)
        assert state["conv"].shape == (2, 32, 3)
        outs = []
        for t in range(16):
            o, state = layer.forward_step(x[:, t : t + 1], state, t)
            outs.append(o)
        step = torch.cat(outs, dim=1)
    err = max_err(full, step)
    assert err < TOL, f"delta chunked vs stepwise mismatch: {err}"
    assert full.shape == x.shape
    return f"chunk-WY vs stepwise max_err={err:.2e}"


# ----------------------------------------------------------------------
# 3. microcolumn bank
# ----------------------------------------------------------------------
def test_microcolumn() -> str:
    torch.manual_seed(3)
    bank = ElasticMicrocolumnBank(32, 8, 16, 2).eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        y_batch = bank(x)
        y_single = bank(x[0:1, 0:1])
    assert y_batch.shape == x.shape
    assert y_single.shape == (1, 1, 32)
    single_err = max_err(y_batch[0:1, 0:1], y_single)
    assert single_err < 1e-4, f"single-token path mismatch: {single_err}"
    assert bank.n_microcolumns == 8

    # Masked routing excludes the masked column.
    mask = torch.ones(8, dtype=torch.bool)
    mask[0] = False
    with torch.no_grad():
        y_mask = bank(x, mc_mask=mask)
    assert y_mask.shape == x.shape

    # Grow then prune restores physical parameter count.
    p0 = bank.total_params()
    bank.grow_microcolumn(noise_std=0.02)
    assert bank.n_microcolumns == 9
    p_grown = bank.total_params()
    assert p_grown > p0, "grow_microcolumn did not add parameters"
    bank.prune_microcolumn(8)
    assert bank.n_microcolumns == 8
    assert bank.total_params() == p0, "prune did not restore parameter count"
    return f"grow/prune {p0}->{p_grown}->{p0}, single-token err={single_err:.2e}"


# ----------------------------------------------------------------------
# 3b. float16 / low-precision numerical safety
# ----------------------------------------------------------------------
def test_fp16_safety() -> str:
    """Masked routing and softmax must not overflow/NaN in float16."""
    torch.manual_seed(30)

    # ElasticMicrocolumnBank in float16 with mc_mask: the old ``-1e9`` mask
    # raised ``value cannot be converted to type c10::Half``.
    bank = ElasticMicrocolumnBank(32, 8, 16, 2).eval().to(torch.float16)
    x = torch.randn(2, 5, 32, dtype=torch.float16)
    mask = torch.ones(8, dtype=torch.bool)
    mask[0] = False
    mask[3] = False
    with torch.no_grad():
        y_plain = bank(x)
        y_masked = bank(x, mc_mask=mask)
        y_single = bank(x[0:1, 0:1], mc_mask=mask)
        y_override = bank(x, mc_mask=mask, top_k_override=1)
    for name, y in (("plain", y_plain), ("masked", y_masked),
                    ("single", y_single), ("override", y_override)):
        assert y.dtype == torch.float16, (name, y.dtype)
        assert bool(torch.isfinite(y).all()), f"microcolumn fp16 {name} has NaN/Inf"

    # Delta layer keeps its fp32 internal buffers: still finite in fp16.
    delta = HippocampalDeltaLayer(32, 2, chunk_size=8).eval().to(torch.float16)
    xd = torch.randn(2, 12, 32, dtype=torch.float16)
    with torch.no_grad():
        yd = delta(xd)
    assert yd.dtype == torch.float16
    assert bool(torch.isfinite(yd).all()), "delta fp16 has NaN/Inf"

    # Tiny end-to-end brain model under float16 (masked routing on all layers).
    torch.manual_seed(31)
    model = BrainLM(tiny_config("brain_pure")).eval().to(torch.float16)
    idx = torch.randint(0, 256, (1, 8))
    masks = {
        i: torch.ones(8, dtype=torch.bool).index_fill_(
            0, torch.tensor([i % 8]), False
        )
        for i in range(2)
    }
    with torch.no_grad():
        logits, loss = model(idx, idx, mc_masks=masks)
    assert loss is not None
    assert bool(torch.isfinite(logits).all()), "brain_pure fp16 logits NaN/Inf"
    assert torch.isfinite(loss), f"brain_pure fp16 loss not finite: {loss}"
    return (
        f"fp16 masked routing finite (bank out range "
        f"[{float(y_masked.float().min()):.2f}, {float(y_masked.float().max()):.2f}]), "
        f"delta ok, brain_pure loss={float(loss):.3f}"
    )


# ----------------------------------------------------------------------
# 3c. tf_matched parameter alignment
# ----------------------------------------------------------------------
def test_tf_matched_alignment() -> str:
    """tf_matched total_params must track brain_pure within 5%."""
    parts = []
    for preset in ("cpu_micro", "colab_t4"):
        cfg_tf = get_preset(preset, "tf_matched")
        cfg_pure = get_preset(preset, "brain_pure")
        assert cfg_tf.arch == "tf_matched"
        p_tf = BrainLM(cfg_tf).count_params()["total_params"]
        p_pure = BrainLM(cfg_pure).count_params()["total_params"]
        gap = abs(p_tf - p_pure) / float(p_pure)
        assert gap < 0.05, (
            f"{preset}: tf_matched={p_tf:,} vs brain_pure={p_pure:,} "
            f"gap={100.0 * gap:.2f}% >= 5%"
        )
        parts.append(
            f"{preset}: tf_matched={p_tf / 1e6:.2f}M vs brain_pure="
            f"{p_pure / 1e6:.2f}M ({100.0 * (p_tf / p_pure - 1.0):+.2f}%, d_ff={cfg_tf.d_ff})"
        )
    # tf_matched shares the dense Llama branch, so it must own no microcolumns.
    cfg = get_preset("cpu_micro", "tf_matched")
    assert cfg.d_ff > get_preset("cpu_micro", "tf").d_ff, cfg.d_ff
    model = BrainLM(cfg)
    assert model.microcolumn_counts() == []
    assert all(not block.is_microcolumn for block in model.blocks)
    return "; ".join(parts)


# ----------------------------------------------------------------------
# 4. models: three-way equivalence + O(1) memory
# ----------------------------------------------------------------------
def test_models() -> str:
    import train_benchmark as tb

    torch.manual_seed(4)
    idx = torch.randint(0, 256, (2, 24))
    errs = {}
    states = {}
    for arch in ("tf", "tf_matched", "brain_pure", "brain_hybrid"):
        torch.manual_seed(5)
        model = BrainLM(tiny_config(arch)).eval()
        with torch.no_grad():
            logits, loss = model(idx, idx)
            state = model.init_state(2, CPU, torch.float32)
            outs = []
            for t in range(idx.shape[1]):
                lg, state = model.forward_step(idx[:, t : t + 1], state, t)
                outs.append(lg)
            step_logits = torch.cat(outs, dim=1)
        err = max_err(logits, step_logits)
        assert loss is not None and torch.isfinite(loss)
        assert err < TOL, f"{arch} full vs step mismatch: {err}"
        errs[arch] = err
        states[arch] = model

    # O(1) state memory for brain_* (delta state + saturated sliding window),
    # O(L) KV-cache growth for tf.
    brain_pure = states["brain_pure"]
    mem_16 = brain_pure.state_memory_bytes(
        tb._build_state_at_depth(brain_pure, 16, CPU, torch.float32)
    )
    mem_256 = brain_pure.state_memory_bytes(
        tb._build_state_at_depth(brain_pure, 256, CPU, torch.float32)
    )
    assert mem_16 == mem_256 and mem_16 > 0, (mem_16, mem_256)

    hybrid = states["brain_hybrid"]
    h_mem_32 = hybrid.state_memory_bytes(
        tb._build_state_at_depth(hybrid, 32, CPU, torch.float32)
    )
    h_mem_256 = hybrid.state_memory_bytes(
        tb._build_state_at_depth(hybrid, 256, CPU, torch.float32)
    )
    assert h_mem_32 == h_mem_256 and h_mem_32 > 0, (h_mem_32, h_mem_256)

    tf = states["tf"]
    t_mem_64 = tf.state_memory_bytes(tb._build_state_at_depth(tf, 64, CPU, torch.float32))
    t_mem_256 = tf.state_memory_bytes(tb._build_state_at_depth(tf, 256, CPU, torch.float32))
    assert t_mem_256 > t_mem_64 > 0, (t_mem_64, t_mem_256)

    return (
        f"eq_err tf={errs['tf']:.1e} pure={errs['brain_pure']:.1e} "
        f"hyb={errs['brain_hybrid']:.1e}; state kb pure {mem_16 / 1024:.1f}@16="
        f"{mem_256 / 1024:.1f}@256, tf {t_mem_64 / 1024:.0f}@{64}->{t_mem_256 / 1024:.0f}@256"
    )


# ----------------------------------------------------------------------
# 5. consolidation: grow + sleep_consolidate shrink
# ----------------------------------------------------------------------
def test_consolidation() -> str:
    torch.manual_seed(6)
    model = BrainLM(tiny_config("brain_pure")).eval()
    before = model.count_params()
    mc_before_grow = model.microcolumn_counts()
    for block in model.blocks:
        block.ffn.grow_microcolumn(noise_std=0.02)
    grown = model.count_params()
    mc_grown = model.microcolumn_counts()
    assert grown["total_params"] > before["total_params"], "grow did not add params"
    assert mc_grown == [m + 1 for m in mc_before_grow]

    probes = [
        (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16)))
        for _ in range(2)
    ]
    replay = HippocampalReplayBuffer(capacity=8, seed=0)
    replay.add_batch(probes[0][0], probes[0][1], 1.0, max_add=2)

    stats = sleep_consolidate(
        model,
        probes,
        replay_buffer=replay,
        tau=10.0,  # force the apoptosis path so we can verify physical shrink
        cap_per_layer=1,
        cand_k=2,
        replay_steps=1,
        replay_lr=1e-4,
        device=CPU,
        adapt_top_k=False,  # isolated below in test_topk_adapt
    )
    assert stats["killed"] >= 1, stats
    assert stats["checks"] >= 1
    assert stats["params_after"] < stats["params_before"], stats
    mc_after = model.microcolumn_counts()
    assert all(a < b for a, b in zip(mc_after, mc_grown)), (mc_grown, mc_after)
    shrink = 1.0 - stats["params_after"] / stats["params_before"]
    return (
        f"grow {before['total_params']}->{grown['total_params']}, "
        f"killed={stats['killed']} mc {mc_grown}->{mc_after}, "
        f"params {stats['params_before']}->{stats['params_after']} (-{100 * shrink:.2f}%)"
    )


# ----------------------------------------------------------------------
# 5b. adaptive top_k contraction in sleep_consolidate
# ----------------------------------------------------------------------
def test_topk_adapt() -> str:
    """Stage B must contract top_k and lower active_params without crashing."""
    torch.manual_seed(7)
    cfg = tiny_config("brain_pure")
    cfg.top_k = 6
    model = BrainLM(cfg).eval()
    before = model.count_params()
    topk0 = [block.ffn.top_k for block in model.blocks]
    assert topk0 == [6, 6], topk0

    probes = [
        (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16)))
        for _ in range(2)
    ]
    replay = HippocampalReplayBuffer(capacity=8, seed=1)
    replay.add_batch(probes[0][0], probes[0][1], 1.0, max_add=2)

    # tau=10.0 forces both stage A (prune) and stage B (top_k - 1) to commit;
    # cap_per_layer=0 disables pruning so only top_k contracts.
    stats = sleep_consolidate(
        model,
        probes,
        replay_buffer=replay,
        tau=10.0,
        cap_per_layer=0,
        replay_steps=1,
        replay_lr=1e-4,
        device=CPU,
        adapt_top_k=True,
        min_top_k_delta=2,
    )
    topk1 = [block.ffn.top_k for block in model.blocks]
    assert stats["topk_before"] == [6, 6], stats["topk_before"]
    assert stats["topk_after"] == topk1, (stats["topk_after"], topk1)
    assert all(a < b for a, b in zip(topk1, topk0)), (topk0, topk1)
    assert all(b >= 4 for b in topk1), topk1
    assert max(b - a for a, b in zip(topk1, topk0)) <= 2, (topk0, topk1)
    assert stats["params_after"] == stats["params_before"], "cap_per_layer=0 must not prune"
    assert stats["active_after"] < stats["active_before"], (
        stats["active_before"],
        stats["active_after"],
    )
    after = model.count_params()
    assert after["active_params"] == stats["active_after"], (after, stats)
    # Model must still run cleanly after the contraction.
    with torch.no_grad():
        logits, loss = model(probes[0][0], probes[0][1])
    assert loss is not None and torch.isfinite(loss), loss

    # A second call must also respect the min_top_k=4 floor.
    stats2 = sleep_consolidate(
        model,
        probes,
        replay_buffer=replay,
        tau=10.0,
        cap_per_layer=0,
        replay_steps=0,
        device=CPU,
        adapt_top_k=True,
        min_top_k_delta=2,
    )
    topk2 = [block.ffn.top_k for block in model.blocks]
    assert all(b >= 4 for b in topk2), topk2
    assert all(a <= b for a, b in zip(topk2, topk1)), (topk1, topk2)
    shrink = 1.0 - stats["active_after"] / stats["active_before"]
    return (
        f"top_k {topk0}->{topk1}->{topk2} (floor 4), active "
        f"{stats['active_before']}->{stats['active_after']} (-{100 * shrink:.2f}%), "
        f"topk_shrinks={stats['topk_shrinks']} (+{stats2['topk_shrinks']})"
    )


# ----------------------------------------------------------------------
# 6. end-to-end train_benchmark CLI
# ----------------------------------------------------------------------
def test_train_benchmark_cli() -> str:
    if os.path.isfile(SMOKE_JSON):
        os.remove(SMOKE_JSON)
    cmd = [
        sys.executable,
        os.path.join(ROOT, "train_benchmark.py"),
        "--preset",
        "cpu_micro",
        "--steps",
        "6",
        "--batch-size",
        "4",
        "--seq-len",
        "64",
        "--bench-lengths",
        "128,256",
        "--decode-tokens",
        "8",
        "--out-json",
        SMOKE_JSON,
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise AssertionError(f"train_benchmark.py failed (rc={proc.returncode}):\n{tail}")
    assert os.path.isfile(SMOKE_JSON), "smoke JSON was not written"
    with open(SMOKE_JSON, "r", encoding="utf-8") as fh:
        res = json.load(fh)

    archs = res.get("archs", {})
    assert set(archs) == {"tf", "tf_matched", "brain_pure", "brain_hybrid"}, sorted(archs)
    assert abs(res["meta"].get("tau", 0.0) - 0.005) < 1e-9, res["meta"].get("tau")
    summary = []
    for arch, r in archs.items():
        eb = r["eval_before"]
        assert eb["loss"] > 0 and eb["ppl"] > 1 and eb["bpb"] > 0
        assert r["train"]["steps"] == 6
        assert r["sample"]["new_bytes"] == 120, r["sample"]["new_bytes"]
        before = r["decode_before"]
        assert set(before) == {"128", "256"}, sorted(before)
        for L in ("128", "256"):
            assert before[L]["decode_tok_s"] > 0
            assert before[L]["state_mem_kb"] > 0
        if arch.startswith("brain"):
            cons = r["consolidation"]
            assert cons is not None, f"{arch}: missing consolidation result"
            assert cons["killed"] >= 1, f"{arch}: no microcolumn killed"
            assert cons["params_after"] < cons["params_before"]
            assert cons["topk_before"] == [8] * 4, cons["topk_before"]
            assert len(cons["topk_after"]) == len(cons["topk_before"])
            assert all(b >= 4 for b in cons["topk_after"]), cons["topk_after"]
            assert all(
                b - a <= 2 for a, b in zip(cons["topk_before"], cons["topk_after"])
            ), (cons["topk_before"], cons["topk_after"])
            assert cons["active_after"] <= cons["active_before"]
            assert r["eval_after"]["loss"] > 0
            assert r["decode_after"] is not None
            shrink = 100.0 * cons["param_shrink_rate"]
            act_shrink = 100.0 * cons["active_shrink_rate"]
            summary.append(
                f"{arch}: loss={eb['loss']:.3f} shrink={shrink:.1f}% "
                f"act={act_shrink:.1f}% mc={cons['mc_after']} topk={cons['topk_after']}"
            )
        else:
            assert r["consolidation"] is None
            summary.append(f"{arch}: loss={eb['loss']:.3f}")
    # O(1) state memory: brain_pure state size must not depend on context length.
    pure = archs["brain_pure"]["decode_before"]
    assert pure["128"]["state_mem_kb"] == pure["256"]["state_mem_kb"]
    tf = archs["tf"]["decode_before"]
    assert tf["256"]["state_mem_kb"] > tf["128"]["state_mem_kb"]
    return "; ".join(summary) + f"; json={os.path.getsize(SMOKE_JSON)}B"


# ----------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------
TESTS: List[Tuple[str, Callable[[], str]]] = [
    ("layers", test_layers),
    ("delta", test_delta),
    ("microcolumn", test_microcolumn),
    ("fp16_safety", test_fp16_safety),
    ("tf_matched", test_tf_matched_alignment),
    ("models", test_models),
    ("consolidation", test_consolidation),
    ("topk_adapt", test_topk_adapt),
    ("train_benchmark_cli", test_train_benchmark_cli),
]


def main() -> int:
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except Exception:
        pass

    t_all = time.perf_counter()
    failed = 0
    print("=" * 72)
    print("Brain-LLM smoke test")
    print("=" * 72)
    for name, fn in TESTS:
        t0 = time.perf_counter()
        try:
            detail = fn()
            dt = time.perf_counter() - t0
            print(f"[PASS] {name:<22} {dt:6.2f}s  {detail}")
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            failed += 1
            print(f"[FAIL] {name:<22} {dt:6.2f}s  {type(exc).__name__}: {exc}")
            traceback.print_exc()
    total = time.perf_counter() - t_all
    print("-" * 72)
    print(f"smoke test: {'PASS' if failed == 0 else f'FAIL ({failed} failed)'} "
          f"| total {total:.2f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
