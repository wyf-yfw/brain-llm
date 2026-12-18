"""Model assembly for Brain-LLM: transformer, pure-delta and hybrid stacks."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .delta import HippocampalDeltaLayer
from .layers import CausalSelfAttention, RMSNorm, RotaryEmbedding, SwiGLU
from .microcolumn import ElasticMicrocolumnBank

_BRAIN_ARCHS = ("brain_pure", "brain_hybrid")
_TF_ARCHS = ("tf", "tf_matched")
_ALL_ARCHS = _TF_ARCHS + _BRAIN_ARCHS


class BrainBlock(nn.Module):
    """One residual block: sequence mixer (attention or delta) + FFN.

    The sequence mixer and the FFN are chosen by ``config.arch``:

    * ``"tf"`` / ``"tf_matched"`` -> CausalSelfAttention (no window) + SwiGLU
      (``tf_matched`` is the same dense Llama stack with a ``d_ff`` chosen so
      its total parameter count matches ``brain_pure``)
    * ``"brain_pure"``   -> HippocampalDeltaLayer + ElasticMicrocolumnBank
    * ``"brain_hybrid"`` -> CausalSelfAttention (windowed) on
      ``config.hybrid_attn_layers``, HippocampalDeltaLayer elsewhere,
      plus ElasticMicrocolumnBank
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        if config.arch not in _ALL_ARCHS:
            raise ValueError(
                f"Unknown arch {config.arch!r}; expected one of {_ALL_ARCHS}"
            )

        self.layer_idx = int(layer_idx)
        self.arch = config.arch
        self.norm1 = RMSNorm(config.d_model)

        # ---- sequence mixer ------------------------------------------
        if config.arch in _TF_ARCHS:
            self.seq: nn.Module = CausalSelfAttention(
                config.d_model, config.n_heads, window_size=None
            )
            self.is_attn = True
        elif config.arch == "brain_pure":
            self.seq = HippocampalDeltaLayer(
                config.d_model, config.n_heads, chunk_size=config.chunk_size
            )
            self.is_attn = False
        else:  # brain_hybrid
            if self.layer_idx in tuple(config.hybrid_attn_layers):
                self.seq = CausalSelfAttention(
                    config.d_model,
                    config.n_heads,
                    window_size=config.window_size,
                )
                self.is_attn = True
            else:
                self.seq = HippocampalDeltaLayer(
                    config.d_model, config.n_heads, chunk_size=config.chunk_size
                )
                self.is_attn = False

        # ---- feed-forward --------------------------------------------
        self.norm2 = RMSNorm(config.d_model)
        if config.arch in _TF_ARCHS:
            self.ffn: nn.Module = SwiGLU(config.d_model, config.d_ff)
            self.is_microcolumn = False
        else:
            self.ffn = ElasticMicrocolumnBank(
                config.d_model,
                config.n_microcolumns,
                config.d_mc,
                config.top_k,
            )
            self.is_microcolumn = True

        self.drop = nn.Dropout(config.dropout)

    # ------------------------------------------------------------------
    # Full-sequence path
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        mc_mask: Optional[torch.Tensor] = None,
        top_k_override: Optional[int] = None,
    ) -> torch.Tensor:
        if self.is_attn:
            seq_out = self.seq(self.norm1(x), rope)
        else:
            seq_out = self.seq(self.norm1(x))
        h = x + self.drop(seq_out)

        if self.is_microcolumn:
            ffn_out = self.ffn(self.norm2(h), mc_mask, top_k_override)
        else:
            ffn_out = self.ffn(self.norm2(h))
        return h + self.drop(ffn_out)

    # ------------------------------------------------------------------
    # Single-token (O(1) memory) path
    # ------------------------------------------------------------------
    def forward_step(
        self,
        x_step: torch.Tensor,
        rope: RotaryEmbedding,
        state: Dict[str, Any],
        pos: int,
        mc_mask: Optional[torch.Tensor] = None,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if self.is_attn:
            seq_out, new_state = self.seq.forward_step(
                self.norm1(x_step), rope, state, pos
            )
        else:
            seq_out, new_state = self.seq.forward_step(
                self.norm1(x_step), state, pos
            )
        h = x_step + self.drop(seq_out)

        if self.is_microcolumn:
            ffn_out = self.ffn(self.norm2(h), mc_mask, top_k_override)
        else:
            ffn_out = self.ffn(self.norm2(h))
        return h + self.drop(ffn_out), new_state


class BrainLM(nn.Module):
    """Full language model wrapping ``BrainBlock`` stacks."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError(
                f"d_model ({config.d_model}) must be divisible by "
                f"n_heads ({config.n_heads})"
            )

        self.config = config
        self.arch = config.arch

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            config.d_model // config.n_heads,
            init_max_len=min(2048, config.max_seq_len),
        )
        self.blocks = nn.ModuleList(
            [BrainBlock(config, i) for i in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying between input embedding and output head.
        self.lm_head.weight = self.tok_emb.weight
        self.drop = nn.Dropout(config.dropout)

        self.apply(self._init_weights)
        self._scale_residual_projections()
        self._restore_delta_biases()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, ElasticMicrocolumnBank):
            # The bank initializes itself with std = d_model ** -0.5, which
            # keeps router logits O(1); keep that instead of 0.02.
            pass

    def _scale_residual_projections(self) -> None:
        """Scale each residual branch output by 1/sqrt(2 * n_layers)."""
        scale = 1.0 / math.sqrt(2.0 * max(1, self.config.n_layers))
        with torch.no_grad():
            for block in self.blocks:
                block.seq.o_proj.weight.mul_(scale)
                if block.is_microcolumn:
                    block.ffn.w_down.mul_(scale)
                else:
                    block.ffn.w_down.weight.mul_(scale)

    def _restore_delta_biases(self) -> None:
        """Restore the delta-rule alpha/beta bias init from ``delta.py``.

        ``_init_weights`` zeroes every Linear bias; the hippocampal layer
        relies on alpha_bias=2.0 / beta_bias=-1.0 for a stable memory decay
        at initialization, so it must be re-applied afterwards.
        """
        with torch.no_grad():
            for block in self.blocks:
                seq = block.seq
                if isinstance(seq, HippocampalDeltaLayer):
                    seq.alpha_proj.bias.fill_(2.0)
                    seq.beta_proj.bias.fill_(-1.0)

    # ------------------------------------------------------------------
    # Full-sequence forward
    # ------------------------------------------------------------------
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        mc_masks: Optional[Dict[int, torch.Tensor]] = None,
        top_k_overrides: Optional[Dict[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if idx.dim() != 2:
            raise ValueError(f"idx must be (B, T), got {tuple(idx.shape)}")

        x = self.drop(self.tok_emb(idx.long()))
        for i, block in enumerate(self.blocks):
            mc_mask = None if mc_masks is None else mc_masks.get(i)
            top_k_override = (
                None if top_k_overrides is None else top_k_overrides.get(i)
            )
            x = block(x, self.rope, mc_mask, top_k_override)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1).long(),
            )
        return logits, loss

    # ------------------------------------------------------------------
    # Incremental (stateful) inference
    # ------------------------------------------------------------------
    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[Dict[str, Any]]:
        """Return per-block initial recurrent state (constant size in T)."""
        return [
            block.seq.init_state(batch_size, device, dtype) for block in self.blocks
        ]

    def forward_step(
        self,
        token_id: torch.Tensor,
        state: List[Dict[str, Any]],
        pos: int,
        mc_masks: Optional[Dict[int, torch.Tensor]] = None,
        top_k_overrides: Optional[Dict[int, int]] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Process a single token; logits come back as (B, 1, V)."""
        if token_id.dim() == 1:
            token_id = token_id.unsqueeze(1)
        if token_id.dim() != 2 or token_id.size(1) != 1:
            raise ValueError(
                f"token_id must be (B,) or (B, 1), got {tuple(token_id.shape)}"
            )
        if len(state) != len(self.blocks):
            raise ValueError(
                f"state has {len(state)} entries but model has "
                f"{len(self.blocks)} blocks"
            )

        x = self.drop(self.tok_emb(token_id.long()))
        new_state: List[Dict[str, Any]] = []
        for i, block in enumerate(self.blocks):
            mc_mask = None if mc_masks is None else mc_masks.get(i)
            top_k_override = (
                None if top_k_overrides is None else top_k_overrides.get(i)
            )
            x, st = block.forward_step(
                x, self.rope, state[i], pos, mc_mask, top_k_override
            )
            new_state.append(st)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, new_state

    # ------------------------------------------------------------------
    # Accounting helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
        if isinstance(obj, torch.Tensor):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from BrainLM._iter_tensors(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from BrainLM._iter_tensors(v)

    @staticmethod
    def state_memory_bytes(state: Any) -> int:
        """Total bytes of every tensor reachable from ``state``."""
        return int(
            sum(t.numel() * t.element_size() for t in BrainLM._iter_tensors(state))
        )

    def count_params(self) -> Dict[str, int]:
        """Return total and per-token-active parameter counts.

        The tied ``lm_head`` weight is counted once. For microcolumn blocks the
        FFN contributes ``ElasticMicrocolumnBank.active_params()`` (router plus
        top-k experts) to ``active_params``.
        """
        total = int(sum(p.numel() for p in self.parameters()))

        active = int(self.tok_emb.weight.numel())
        active += int(self.norm_f.weight.numel())
        for block in self.blocks:
            active += int(block.norm1.weight.numel())
            active += int(block.norm2.weight.numel())
            active += int(sum(p.numel() for p in block.seq.parameters()))
            if block.is_microcolumn:
                active += int(block.ffn.active_params())
            else:
                active += int(sum(p.numel() for p in block.ffn.parameters()))

        return {"total_params": total, "active_params": active}

    def microcolumn_counts(self) -> List[int]:
        """Microcolumn count per microcolumn-bearing block (empty for 'tf')."""
        return [
            int(block.ffn.n_microcolumns)
            for block in self.blocks
            if block.is_microcolumn
        ]

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        """Autoregressive sampling with per-token ``forward_step`` (O(1) memory)."""
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.dim() != 2:
            raise ValueError(
                f"prompt_ids must be (B, T) or (T,), got {tuple(prompt_ids.shape)}"
            )

        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        prompt_ids = prompt_ids.to(device=device, dtype=torch.long)
        batch, prompt_len = prompt_ids.shape

        state = self.init_state(batch, device, dtype)
        logits: Optional[torch.Tensor] = None
        for t in range(prompt_len):
            logits, state = self.forward_step(prompt_ids[:, t : t + 1], state, t)

        out = [prompt_ids]
        if logits is None:
            # Empty prompt: seed with a zero token at position 0.
            seed = torch.zeros(batch, 1, dtype=torch.long, device=device)
            logits, state = self.forward_step(seed, state, 0)
            out = [seed]
            prompt_len = 1

        for i in range(int(max_new_tokens)):
            next_logits = logits[:, -1, :]
            scaled = (
                next_logits / float(temperature)
                if temperature is not None and temperature > 0
                else next_logits
            )
            if top_k is not None and int(top_k) > 0:
                k = min(int(top_k), scaled.size(-1))
                kth = torch.topk(scaled, k, dim=-1).values[:, -1:]
                scaled = scaled.masked_fill(scaled < kth, float("-inf"))
            probs = torch.softmax(scaled.float(), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            out.append(next_tok)
            logits, state = self.forward_step(next_tok, state, prompt_len + i)

        return torch.cat(out, dim=1)
