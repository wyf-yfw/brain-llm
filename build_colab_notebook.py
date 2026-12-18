#!/usr/bin/env python3
"""Build the self-contained Colab T4 notebook for Brain-LLM.

Reads the latest sources of ``brain_llm/*.py`` + ``train_benchmark.py`` and
emits ``Brain_LLM_Colab_T4.ipynb`` with four clean cells:

1. markdown overview + Colab T4 instructions
2. GPU environment self-check (nvidia-smi + torch.cuda)
3. one-click materialisation of every Python source into the workspace
4. one-click ``colab_t4`` four-way benchmark run + summary / sample display
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_NAME = "Brain_LLM_Colab_T4.ipynb"

BRAIN_LLM_FILES = [
    "__init__.py",
    "config.py",
    "data.py",
    "layers.py",
    "delta.py",
    "microcolumn.py",
    "models.py",
    "consolidation.py",
]
EXTRA_FILES = ["train_benchmark.py"]


def read_sources() -> Dict[str, str]:
    """Return {workspace_relative_path: source_text} for all files to embed."""
    files: Dict[str, str] = {}
    missing: List[str] = []
    for name in BRAIN_LLM_FILES:
        path = os.path.join(ROOT, "brain_llm", name)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        with open(path, "r", encoding="utf-8") as f:
            files[f"brain_llm/{name}"] = f.read()
    for name in EXTRA_FILES:
        path = os.path.join(ROOT, name)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        with open(path, "r", encoding="utf-8") as f:
            files[name] = f.read()
    if missing:
        raise FileNotFoundError("Missing source files: " + ", ".join(missing))
    return files


def cell_markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def cell_code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_markdown_cell() -> dict:
    md = """# Brain-LLM on Colab T4 — 四架构训练、巩固凋亡与长上下文解码实测

本 Notebook **单文件自包含**：第 3 个单元会把 `brain_llm` 全部源码与
`train_benchmark.py` 写入 Colab 工作区，第 4 个单元一键跑完整对比实验。

## 架构简介

| 架构 | 序列混合器 | FFN | 推理状态 |
|---|---|---|---|
| `tf` | 全因果自注意力 `CausalSelfAttention`（KV-Cache 随长度线性增长） | `SwiGLU` | O(L) KV-Cache |
| `tf_matched` | 同 `tf`（稠密 Llama 基线），`d_ff` 调参使总参数与 `brain_pure` 对齐（< 5%） | `SwiGLU` | O(L) KV-Cache |
| `brain_pure` | 海马体 delta-rule 层 `HippocampalDeltaLayer`（chunk-parallel WY 形式） | 弹性稀疏微柱 `ElasticMicrocolumnBank`（top-k 路由） | O(1) 循环状态 S + conv |
| `brain_hybrid` | 指定层用滑动窗口注意力，其余层用 delta-rule | 弹性稀疏微柱 | 窗口层 O(window)，delta 层 O(1) |

训练闭环包含：AdamW（weight_decay=0.05）、grad clip 1.0、5% warmup + cosine
decay；brain_* 每 4 步向 `HippocampalReplayBuffer` 写入样本；训练后评测独立
`val_eval` 的 loss / PPL / BPB 并生成 120 字节样本。

**R4 两阶段护栏凋亡**（仅 brain_*，默认 `tau=0.005`）：

1. 阶段 A（物理剪枝）：在 `val_probe` 探针上评估候选微柱删除的 loss 变化
   （`cap_per_layer=2, cand_k=4`），仅当 ΔLoss ≤ tau 才物理剪枝；
2. 阶段 B（自适应 `top_k` 收缩，`adapt_top_k=True, min_top_k_delta=2`）：
   逐层反事实探测 `top_k - 1` 路由（`top_k_overrides`），若 ΔLoss ≤ tau
   则正式提交 `top_k -= 1`（下限 4），直接降低单步激活参数量 `active params`。

每次结构变更后用 replay buffer 做 8 步低学习率补偿，最后回到完全独立的
`val_eval` 验证没有掉点，并测量物理参数收缩率、激活参数收缩率与剪枝后
的解码二次加速。报告同步展示 `top_k before -> after`。

FP16 数值安全：屏蔽路由 logits 使用 `torch.finfo(scores.dtype).min`（而非
`-1e9`，后者在 float16 下溢出），softmax 统一在 float32 里计算再转回。

数据防泄漏：`load_byte_splits` 得到 train / val，val 再对半切成 `val_probe`
（仅用于 R4 护栏）与 `val_eval`（最终无偏评测）。

## Colab T4 使用指引

1. 顶部菜单 **Runtime → Change runtime type → Hardware accelerator** 选择 **T4 GPU**，保存。
2. 建议按顺序执行单元 2 → 3 → 4（单元 3 会覆盖写入源码，改了本地源码后重新生成本 Notebook 即可）。
3. 首次运行会自动下载 TinyStories valid 数据集（约 22 MB）到 `/content/data`，之后走本地缓存。
4. 预期耗时（T4，colab_t4 preset：d_model=384, 8 层, 2000 步, batch 24, seq 512）：
   - 单元 2 环境自检：< 10 秒
   - 单元 3 源码展开：< 5 秒
   - 单元 4 四架构对比训练 + 巩固凋亡 + 长上下文（512/2048/4096/8192）解码实测：
     约 **10–18 分钟**（视 T4 分配与是否首次下载数据而定），汇总表与样例会在末尾打印，
     完整 JSON 保存到 `results/colab_t4_benchmark.json`。
"""
    return cell_markdown(md)


def build_env_cell() -> dict:
    code = '''# --- Cell 2: GPU environment self-check --------------------------------
import os
import platform
import subprocess
import sys

print("python :", sys.version.split()[0], "|", platform.platform())
try:
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout)
except Exception as exc:  # noqa: BLE001
    print("nvidia-smi not available:", exc)

import torch

print("torch           :", torch.__version__, "| built cuda:", torch.version.cuda)
print("cuda available  :", torch.cuda.is_available())
print("cpu count       :", os.cpu_count(), "| default threads:", torch.get_num_threads())

if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    bf16 = bool(torch.cuda.is_bf16_supported())
    print("device          :", idx, "|", torch.cuda.get_device_name(idx))
    print("capability      :", f"sm_{props.major}{props.minor}",
          "| vram:", round(props.total_memory / 1024 ** 3, 2), "GB")
    print("bf16 supported  :", bf16)
    print("amp dtype       :", "bfloat16" if bf16 else "float16 (GradScaler enabled)")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    c = (a @ b).float().sum().item()
    torch.cuda.synchronize()
    print("fp16 matmul ok  :", round(c, 4))
else:
    print("WARNING: no CUDA GPU detected. Switch Runtime -> Change runtime type -> T4 GPU.")
    print("The colab_t4 preset still runs on CPU but is very slow; for a quick local check use:")
    print("  python3 train_benchmark.py --preset cpu_micro --steps 400")
'''
    return cell_code(code)


def build_write_cell(files: Dict[str, str]) -> dict:
    header = '''# --- Cell 3: materialise brain_llm + train_benchmark.py ----------------
# Fully self-contained: every source file is embedded below and written to the
# current Colab workspace (/content) so no git clone or extra download is needed.
import json
import os

FILES = json.loads(r"""'''
    footer = '''""")

for rel_path, content in FILES.items():
    abs_path = os.path.join(os.getcwd(), rel_path)
    os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    print(f"wrote {rel_path:<28} {len(content):>7} chars")

for d in ("data", "results", "tests"):
    os.makedirs(os.path.join(os.getcwd(), d), exist_ok=True)

print("workspace:", os.getcwd())
print("files ready:", len(FILES))
'''
    payload = json.dumps(files, ensure_ascii=False, indent=0)
    # Guard: JSON payload must not terminate the raw triple-quoted string.
    if '"""' in payload:
        payload = payload.replace('"""', '\\"\\"\\"')
    return cell_code(header + payload + "\n" + footer)


def build_run_cell() -> dict:
    code = '''# --- Cell 4: full four-way colab_t4 benchmark --------------------------
# Trains tf / tf_matched / brain_pure / brain_hybrid on T4, runs R4
# consolidation apoptosis (adaptive top_k contraction, tau=0.005) for the
# brain_* archs, benchmarks decode speed + state memory up to 8192 ctx,
# and writes results/colab_t4_benchmark.json.
!python3 train_benchmark.py --preset colab_t4 --steps 2000 --archs tf,tf_matched,brain_pure,brain_hybrid --tau 0.005 --bench-lengths 512,2048,4096,8192

import json
import os

from IPython.display import Markdown, display

out_path = "results/colab_t4_benchmark.json"
if not os.path.isfile(out_path):
    print("benchmark did not produce", out_path)
else:
    with open(out_path, "r", encoding="utf-8") as fh:
        res = json.load(fh)

    meta = res.get("meta", {})
    lines = [
        "## Brain-LLM colab_t4 实测结果",
        f"- device: `{meta.get('device')}` / `{meta.get('device_name')}` / dtype `{meta.get('dtype')}`",
        f"- steps={meta.get('steps')} batch_size={meta.get('batch_size')} "
        f"seq_len={meta.get('seq_len')} lr={meta.get('lr')} best/last archs={meta.get('archs')}",
        f"- train/val_probe/val_eval bytes: "
        f"{(meta.get('dataset') or {}).get('train_bytes')} / "
        f"{(meta.get('dataset') or {}).get('val_probe_bytes')} / "
        f"{(meta.get('dataset') or {}).get('val_eval_bytes')}",
        f"- total elapsed: {meta.get('total_elapsed_s', 0.0):.1f}s",
        f"- R4 guardrail tau={meta.get('tau')} adapt_top_k={meta.get('adapt_top_k')}",
        "",
        "### 训练 / 评测 / 巩固凋亡汇总",
        "",
        "| Arch | Params (M) | Active (M) | Train Loss | Val Loss | PPL | BPB | "
        "Post-Consol Loss | Delta Loss | Param Shrink | Active Shrink | MC before -> after | top_k before -> after |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(v, nd=4):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        return str(v)

    for arch, r in (res.get("archs") or {}).items():
        tr = r.get("train") or {}
        eb = r.get("eval_before") or {}
        cons = r.get("consolidation") or {}
        ea = r.get("eval_after") or {}
        params = r.get("params") or {}
        post = fmt(ea.get("loss")) if ea else "-"
        delta = fmt(ea["loss"] - eb.get("loss", 0.0)) if ea else "-"
        shrink = f"{100.0 * cons.get('param_shrink_rate', 0.0):.2f}%" if cons else "-"
        act_shrink = f"{100.0 * cons.get('active_shrink_rate', 0.0):.2f}%" if cons else "-"
        mc = f"{cons.get('mc_before')} -> {cons.get('mc_after')}" if cons else "-"
        topk = f"{cons.get('topk_before')} -> {cons.get('topk_after')}" if cons else "-"
        lines.append(
            f"| {arch} | {params.get('total_params', 0) / 1e6:.2f} | "
            f"{params.get('active_params', 0) / 1e6:.2f} | {fmt(tr.get('final_loss'))} | "
            f"{fmt(eb.get('loss'))} | {fmt(eb.get('ppl'), 2)} | {fmt(eb.get('bpb'))} | "
            f"{post} | {delta} | {shrink} | {act_shrink} | {mc} | {topk} |"
        )

    lines += [
        "",
        "### 长上下文解码速度与状态内存",
        "",
        "| Arch | Context Len | Decode tok/s | State KB | Post-Consol tok/s | Speedup | Post-Consol State KB |",
        "|---|---|---|---|---|---|---|",
    ]
    for arch, r in (res.get("archs") or {}).items():
        before = r.get("decode_before") or {}
        after = r.get("decode_after") or {}
        for L in meta.get("bench_lengths") or []:
            b = before.get(str(L)) or {}
            a = after.get(str(L)) or {}
            tok_b = b.get("decode_tok_s")
            tok_a = a.get("decode_tok_s")
            speedup = f"{tok_a / tok_b:.2f}x" if tok_b and tok_a else "-"
            lines.append(
                f"| {arch} | {L} | {fmt(tok_b, 2)} | {fmt(b.get('state_mem_kb'), 1)} | "
                f"{fmt(tok_a, 2)} | {speedup} | {fmt(a.get('state_mem_kb'), 1)} |"
            )

    lines += ["", "### 生成样例（prompt + 120 new bytes）", ""]
    for arch, r in (res.get("archs") or {}).items():
        sample = r.get("sample") or {}
        cont = (sample.get("continuation") or "").replace("\\n", "\\\\n")
        lines.append(f"- **{arch}**: `{sample.get('prompt', '')}{cont}`")

    lines += [
        "",
        f"完整 JSON 已保存到 `{out_path}`（含每个 arch 的训练历史、逐长度 decode 明细与 consolidate 原始计数）。",
    ]
    display(Markdown("\\n".join(lines)))
    print(json.dumps({a: (r.get("eval_before") or {}).get("loss") for a, r in (res.get("archs") or {}).items()}, indent=2))
'''
    return cell_code(code)


def build_notebook(files: Dict[str, str]) -> dict:
    cells = [
        build_markdown_cell(),
        build_env_cell(),
        build_write_cell(files),
        build_run_cell(),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": OUT_NAME,
                "provenance": [],
                "gpuType": "T4",
                "toc_visible": True,
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
                "mimetype": "text/x-python",
                "file_extension": ".py",
                "pygments_lexer": "ipython3",
            },
        },
        "cells": cells,
    }


def main() -> int:
    files = read_sources()
    nb = build_notebook(files)
    out_path = os.path.join(ROOT, OUT_NAME)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    # Validate round-trip + structure.
    with open(out_path, "r", encoding="utf-8") as fh:
        loaded = json.load(fh)
    assert loaded["nbformat"] == 4
    assert len(loaded["cells"]) == 4, f"expected 4 cells, got {len(loaded['cells'])}"
    assert loaded["cells"][0]["cell_type"] == "markdown"
    for idx in (1, 2, 3):
        assert loaded["cells"][idx]["cell_type"] == "code"

    embedded = [f for f in files]
    size = os.path.getsize(out_path)
    print(f"embedded files ({len(embedded)}): " + ", ".join(embedded))
    print(f"total source bytes: {sum(len(v) for v in files.values())}")
    print(f"wrote {out_path} ({size:,} bytes, {len(loaded['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
