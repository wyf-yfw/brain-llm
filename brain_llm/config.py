"""Model configuration and presets for Brain-LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ModelConfig:
    arch: str = "brain_pure"  # "tf" | "tf_matched" | "brain_pure" | "brain_hybrid"
    vocab_size: int = 256
    d_model: int = 160
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 448
    n_microcolumns: int = 16
    d_mc: int = 48
    top_k: int = 8
    window_size: int = 128
    hybrid_attn_layers: Tuple[int, ...] = (2,)
    chunk_size: int = 32
    max_seq_len: int = 8192
    dropout: float = 0.0


_PRESETS = {
    "cpu_micro": dict(
        d_model=160,
        n_layers=4,
        n_heads=4,
        d_ff=448,
        n_microcolumns=16,
        d_mc=48,
        top_k=8,
        window_size=128,
        hybrid_attn_layers=(2,),
        chunk_size=32,
    ),
    "colab_t4": dict(
        d_model=384,
        n_layers=8,
        n_heads=6,
        d_ff=1024,
        n_microcolumns=16,
        d_mc=112,
        top_k=8,
        window_size=256,
        hybrid_attn_layers=(3, 7),
        chunk_size=64,
    ),
}

# ``tf_matched`` is a dense Llama (CausalSelfAttention + SwiGLU) whose total
# parameter count matches ``brain_pure`` for the same preset.  Adding the
# 3*d_model*d_ff FFN on top of 4*d_model^2 attention per layer, the values
# below land inside the 5% alignment budget of ``brain_pure``:
#   cpu_micro: 2,141,600 vs 2,047,712 (+4.58%)
#   colab_t4 : 23,697,792 vs 22,620,128 (+4.76%)
_TF_MATCHED_D_FF = {
    "cpu_micro": 880,
    "colab_t4": 2048,
}

_ARCHS = ("tf", "tf_matched", "brain_pure", "brain_hybrid")


def get_preset(preset: str, arch: str) -> ModelConfig:
    """Return a ModelConfig for the given preset name and architecture."""
    if preset not in _PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}; available: {sorted(_PRESETS)}"
        )
    if arch not in _ARCHS:
        raise ValueError(
            f"Unknown arch {arch!r}; expected one of {list(_ARCHS)}"
        )
    params = dict(_PRESETS[preset])
    if arch == "tf_matched":
        # Dense Llama baseline sized to match ``brain_pure`` total_params
        # within the 5% alignment budget (see tests/smoke_test.py).
        params["d_ff"] = int(_TF_MATCHED_D_FF[preset])
    params["arch"] = arch
    return ModelConfig(**params)
