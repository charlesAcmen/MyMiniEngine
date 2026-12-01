"""
Bare-bone Qwen3 transformer in pure PyTorch.

No HuggingFace model classes — just nn.Module, nn.Linear, and manual
attention with KV cache.  Weight names match the HuggingFace checkpoint
so we can load safetensors directly via load_state_dict().

Architecture (Qwen3-4B as reference):
    Embedding(151936, 2560)
    36 x TransformerBlock:
        RMSNorm → Attention(GQA + QK-Norm + RoPE) → RMSNorm → SwiGLU MLP
    RMSNorm
    LM Head (tied with embedding)
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from miniengine.compilation import EAGER_PAGED_DECODE_OPS, PagedDecodeOps
from miniengine.functional import (
    apply_rotary_emb as _apply_rotary_emb,
    rms_norm,
    swiglu_mlp,
)

logger = logging.getLogger(__name__)


# ── Config ──────────────────────────────────────────────────────────────


@dataclass
class ModelConfig:
    """Model architecture config, loaded from HuggingFace config.json."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128  # explicit, NOT hidden_size // num_heads
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True

    @classmethod
    def from_pretrained(cls, model_path: str) -> ModelConfig:
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_hidden_layers=hf.num_hidden_layers,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads),
            rms_norm_eps=hf.rms_norm_eps,
            rope_theta=getattr(hf, "rope_theta", 10000.0),
            max_position_embeddings=getattr(hf, "max_position_embeddings", 4096),
            tie_word_embeddings=getattr(hf, "tie_word_embeddings", False),
        )


@dataclass(frozen=True)
class PagedAttentionOps:
    """FlashAttention entry points installed once for paged execution."""

    #...:multiple parameters of any type potential
    #torch.Tensor:return type
    prefill: Callable[..., torch.Tensor]
    decode: Callable[..., torch.Tensor]


# ── Building blocks ─────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Precomputes and caches cos/sin tables, indexed by position_ids at
    forward time.  The cache grows on-demand so we never allocate for the
    full 256K context upfront.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cached_len: int = 0

    def _build_cache(self, length: int) -> None:
        """Compute positions and frequencies in FP32 before storing model-dtype tables."""
        # model.to(dtype=...) also casts inv_freq. Casting it back to FP32
        # cannot recover lost precision, so rebuild from the original scalars.
        inv_freq = 1.0 / (
            self.theta ** (
                torch.arange(
                    0, self.head_dim, 2, device=self.inv_freq.device,
                    dtype=torch.float32,
                ) / self.head_dim
            )
        )
        positions = torch.arange(
            length, device=self.inv_freq.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        # Attention and KV writes still consume the configured model dtype.
        self._cos = emb.cos().to(dtype=self.inv_freq.dtype)
        self._sin = emb.sin().to(dtype=self.inv_freq.dtype)
        self._cached_len = length

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.Tensor,
        required_cache_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            position_ids: (batch, seq_len) integer positions.
            required_cache_len: Minimum number of cached RoPE rows needed to
                cover every position in ``position_ids``.

        Returns:
            cos, sin each of shape (batch, 1, seq_len, head_dim) —
            broadcastable over the head dimension.
        """
        if self._cos is None or required_cache_len > self._cached_len:
            length = max(required_cache_len, self._cached_len * 2, 256)
            # M2 reference: constructing positions in the model dtype loses
            # adjacent positions (e.g. BF16 256/257 both become 256).
            # t = torch.arange(length, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
            # freqs = torch.outer(t, self.inv_freq)  # (length, head_dim/2)
            # Duplicate each frequency block for split-half RoPE:
            # [theta_0, ..., theta_n, theta_0, ..., theta_n].
            # emb = torch.cat([freqs, freqs], dim=-1)  # (length, head_dim)
            # self._cos = emb.cos()
            # self._sin = emb.sin()
            self._build_cache(length)

        # Index into cache: (batch, seq_len, head_dim) → add head dim
        cos = self._cos[position_ids].unsqueeze(2)  # (batch, seq_len, 1, head_dim)
        sin = self._sin[position_ids].unsqueeze(2)
        return cos, sin


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Apply RoPE to x.

    x:   (batch, num_heads, seq_len, head_dim)
    cos: (batch, seq_len, 1, head_dim)  — broadcast over heads
    sin: same shape as cos

    We transpose cos/sin to match x's layout: (batch, 1, seq_len, head_dim).
    """
    cos = cos.transpose(1, 2)  # → (batch, 1, seq_len, head_dim)
    sin = sin.transpose(1, 2)
    return _apply_rotary_emb(x, cos, sin)


# ── Attention ───────────────────────────────────────────────────────────


class Attention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA), QK-Norm,
    and Rotary Position Embeddings.

    Q projects to  num_attention_heads  × head_dim
    K projects to  num_key_value_heads  × head_dim
    V projects to  num_key_value_heads  × head_dim
    O projects back to hidden_size
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        # Qwen3: RMSNorm on Q and K after projection (per-head)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._paged_ops: PagedAttentionOps | None = None

    def set_paged_ops(self, ops: PagedAttentionOps) -> None:
        """Install the optional paged-attention backend before serving starts."""
        self._paged_ops = ops

    def _require_paged_ops(self) -> PagedAttentionOps:
        if self._paged_ops is None:
            raise RuntimeError("paged attention operations have not been installed")
        return self._paged_ops

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            hidden:   (batch, seq_len, hidden_size)
            cos, sin: from RotaryEmbedding, broadcastable
            kv_cache: optional (cached_k, cached_v) each
                      (batch, num_kv_heads, cache_len, head_dim)
            attention_mask: optional boolean mask broadcastable to
                      (batch, num_heads, query_len, kv_len). True means the
                      KV position is visible; False masks padded KV entries.
                      M1 batched decode will use (batch, 1, 1, kv_len).

        Returns:
            output:       (batch, seq_len, hidden_size)
            new_kv_cache: (k, v) with updated cache
        """
        bsz, seq_len, _ = hidden.shape

        # Project Q, K, V and reshape to (batch, heads, seq_len, head_dim)
        q = self.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # Append to KV cache
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        # GQA: expand KV heads to match Q heads
        if self.num_kv_groups > 1:
            #None:Group dimension, expand to match Q heads
            k = k[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            #-1:automatically infer the size of the new dimension, which is the number of heads divided by the number of KV heads
            #Hkv*G = HQ
            k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

        # Scaled dot-product attention (uses Flash Attention when available).
        # Keep the legacy no-mask call unchanged: it is the single-request
        # baseline path, and it must retain its original causal semantics.
        is_causal = kv_cache is None and seq_len > 1
        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            # Do not combine is_causal with an explicit mask. For M1 decode,
            # q has length 1 and this mask only removes batch-padding slots.
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, is_causal=False
            )

        # Merge heads → project back
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), new_kv

    def forward_paged_prefill(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Run packed causal prefill and persist K/V in the page pool.

        ``hidden`` is packed as ``(total_tokens, hidden_size)``. FlashAttention
        consumes ``(total_tokens, heads, head_dim)`` and ``cu_seqlens`` keeps
        requests logically separate without padding. The pool write stores
        rotated K, matching the M1 cache semantics used after RoPE.
        """
        total_tokens = hidden.shape[0]
        #for rotary embedding, we need to add a batch dimension to the hidden tensor
        hidden_batched = hidden.unsqueeze(0)

        q = self.q_proj(hidden_batched).view(
            1, total_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_batched).view(
            1, total_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_batched).view(
            1, total_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = apply_rotary_emb(self.q_norm(q), cos, sin)
        k = apply_rotary_emb(self.k_norm(k), cos, sin)

        # FA varlen uses token-major tensors and supports GQA directly, so the
        # paged path never expands KV heads to the number of query heads.
        q_tokens = q.squeeze(0).transpose(0, 1).contiguous()
        k_tokens = k.squeeze(0).transpose(0, 1).contiguous()
        v_tokens = v.squeeze(0).transpose(0, 1).contiguous()

        # Flatten (physical_page, offset_in_page) into one stable slot axis.
        # index_copy_ updates the pre-allocated storage without growing it.
        k_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
            0, slot_mapping, k_tokens
        )
        v_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
            0, slot_mapping, v_tokens
        )

        out = self._require_paged_ops().prefill(
            q_tokens,
            k_tokens,
            v_tokens,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            causal=True,
        )
        out = out.reshape(total_tokens, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def forward_paged_prefill_suffix(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_table: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        """Attend from newly packed suffixes into their full paged histories."""
        total_tokens = hidden.shape[0]
        hidden_batched = hidden.unsqueeze(0)

        q = self.q_proj(hidden_batched).view(
            1, total_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_batched).view(
            1, total_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_batched).view(
            1, total_tokens, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = apply_rotary_emb(self.q_norm(q), cos, sin)
        k = apply_rotary_emb(self.k_norm(k), cos, sin)
        q_tokens = q.squeeze(0).transpose(0, 1).contiguous()
        k_tokens = k.squeeze(0).transpose(0, 1).contiguous()
        v_tokens = v.squeeze(0).transpose(0, 1).contiguous()

        k_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
            0, slot_mapping, k_tokens
        )
        v_cache.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
            0, slot_mapping, v_tokens
        )

        out = self._require_paged_ops().prefill(
            q_tokens,
            k_cache,
            v_cache,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            causal=True,
            block_table=block_table,
        )
        out = out.reshape(total_tokens, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def forward_paged_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Append one token per request and attend through physical pages.

        Inputs are ``(batch, 1, heads, head_dim)``. The FA kernel writes
        ``k`` and ``v`` in place at each pre-append ``cache_seqlens`` position
        and reads older tokens through ``block_table``.
        """
        #[total_tokens, hidden_size] → [batch, 1, hidden_size]
        # batch_size, query_len, _ = hidden.shape
        # q = self.q_proj(hidden).view(
        #     batch_size, query_len, self.num_heads, self.head_dim
        # ).transpose(1, 2)
        # k = self.k_proj(hidden).view(
        #     batch_size, query_len, self.num_kv_heads, self.head_dim
        # ).transpose(1, 2)
        # v = self.v_proj(hidden).view(
        #     batch_size, query_len, self.num_kv_heads, self.head_dim
        # ).transpose(1, 2)

        # q = apply_rotary_emb(self.q_norm(q), cos, sin)
        # k = apply_rotary_emb(self.k_norm(k), cos, sin)

        # q_decode = q.transpose(1, 2).contiguous()
        # k_decode = k.transpose(1, 2).contiguous()
        # v_decode = v.transpose(1, 2).contiguous()
        # out = flash_attn_with_kvcache(
        #     q_decode,
        #     k_cache,
        #     v_cache,
        #     k=k_decode,
        #     v=v_decode,
        #     cache_seqlens=cache_seqlens,
        #     block_table=block_table,
        #     causal=True,
        # )
        # out = out.reshape(batch_size, query_len, self.num_heads * self.head_dim)
        # return self.o_proj(out)
        out = self._require_paged_ops().decode(
            q,
            k_cache,
            v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            block_table=block_table,
            causal=True,
        )
        return out


# ── MLP ─────────────────────────────────────────────────────────────────


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_mlp(
            x,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
        )


# ── Transformer block ──────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    """Pre-norm transformer layer: LN → Attn → residual → LN → MLP → residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._paged_decode_ops = EAGER_PAGED_DECODE_OPS
        self._rms_norm_eps = config.rms_norm_eps

    def set_paged_decode_ops(self, ops: PagedDecodeOps) -> None:
        """Install eager or compiled tensor regions before serving starts."""
        self._paged_decode_ops = ops

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden, new_kv = self.self_attn(
            hidden, cos, sin, kv_cache, attention_mask
        )
        hidden = residual + hidden

        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        hidden = residual + hidden

        return hidden, new_kv

    def forward_paged_prefill(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Run one transformer layer over a packed ragged prefill batch."""
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = self.self_attn.forward_paged_prefill(
            hidden,
            cos,
            sin,
            k_cache,
            v_cache,
            slot_mapping,
            cu_seqlens,
            max_seqlen,
        )
        hidden = residual + hidden

        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        return residual + hidden

    def forward_paged_prefill_suffix(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_table: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        """Run one layer over query suffixes with committed paged prefixes."""
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = self.self_attn.forward_paged_prefill_suffix(
            hidden,
            cos,
            sin,
            k_cache,
            v_cache,
            slot_mapping,
            cu_seqlens_q,
            cu_seqlens_k,
            block_table,
            max_seqlen_q,
            max_seqlen_k,
        )
        hidden = residual + hidden

        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        return residual + hidden

    def forward_paged_decode(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Run one transformer layer for a one-token paged decode batch."""
        residual = hidden
        # old imple:launch pytorch one step by one
        # hidden = self.input_layernorm(hidden)
        # hidden = self.self_attn.forward_paged_decode(
        #     hidden,
        #     cos,
        #     sin,
        #     k_cache,
        #     v_cache,
        #     cache_seqlens,
        #     block_table,
        #     flash_attn_with_kvcache,
        # )
        # hidden = residual + hidden

        # residual = hidden
        # hidden = self.post_attention_layernorm(hidden)
        # hidden = self.mlp(hidden)
        # return residual + hidden



        #new imple:torch.compile
        q, k, v = self._paged_decode_ops.pre_attention(
            hidden,
            cos,
            sin,
            self.input_layernorm.weight,
            self.self_attn.q_proj.weight,
            self.self_attn.k_proj.weight,
            self.self_attn.v_proj.weight,
            self.self_attn.q_norm.weight,
            self.self_attn.k_norm.weight,
            self._rms_norm_eps,
            self.self_attn.num_heads,
            self.self_attn.num_kv_heads,
            self.self_attn.head_dim,
        )
        attention_output = self.self_attn.forward_paged_decode(
            q,
            k,
            v,
            k_cache,
            v_cache,
            cache_seqlens,
            block_table,
        )
        return self._paged_decode_ops.post_attention(
            attention_output,
            residual,
            self.self_attn.o_proj.weight,
            self.post_attention_layernorm.weight,
            self.mlp.gate_proj.weight,
            self.mlp.up_proj.weight,
            self.mlp.down_proj.weight,
            self._rms_norm_eps,
        )


# ── Full model ──────────────────────────────────────────────────────────


class TransformerModel(nn.Module):
    """The core transformer: embedding → N layers → final norm."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, theta=config.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        rope_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            input_ids:    (batch, seq_len)
            position_ids: (batch, seq_len)
            kv_caches:    list of per-layer (key, value) caches, or None
            attention_mask: optional mask shared by all layers. Its KV axis
                            must match each layer's post-concatenation KV length.

        Returns:
            hidden:         (batch, seq_len, hidden_size)
            new_kv_caches:  list of per-layer (key, value) with appended tokens
        """
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, rope_cache_len)

        new_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            kv = kv_caches[i] if kv_caches is not None else None
            hidden, new_kv = layer(hidden, cos, sin, kv, attention_mask)
            new_kv_caches.append(new_kv)

        hidden = self.norm(hidden)
        return hidden, new_kv_caches

    def forward_paged_prefill(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        slot_mapping: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Run every layer over one packed token axis without prompt padding."""
        hidden = self.embed_tokens(input_ids)
        # RotaryEmbedding keeps its original batch-shaped API. A synthetic
        # batch dimension represents the one packed token stream; cu_seqlens
        # still prevents attention from crossing request boundaries.
        # Prompts start at position zero, so max_seqlen is the RoPE cache bound:
        # a longest prompt of 5 uses positions 0..4 and needs 5 cached rows.
        cos, sin = self.rotary_emb(position_ids.unsqueeze(0), max_seqlen)

        for layer, (k_cache, v_cache) in zip(self.layers, kv_caches):
            hidden = layer.forward_paged_prefill(
                hidden,
                cos,
                sin,
                k_cache,
                v_cache,
                slot_mapping,
                cu_seqlens,
                max_seqlen,
            )
        return self.norm(hidden)

    def forward_paged_prefill_suffix(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        slot_mapping: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_table: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        """Run every layer for packed suffixes against their paged histories."""
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids.unsqueeze(0), max_seqlen_k)

        for layer, (k_cache, v_cache) in zip(self.layers, kv_caches):
            hidden = layer.forward_paged_prefill_suffix(
                hidden,
                cos,
                sin,
                k_cache,
                v_cache,
                slot_mapping,
                cu_seqlens_q,
                cu_seqlens_k,
                block_table,
                max_seqlen_q,
                max_seqlen_k,
            )
        return self.norm(hidden)

    def forward_paged_decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        rope_cache_len: int,
    ) -> torch.Tensor:
        """Run every layer while all historical K/V stays in the pool."""
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, rope_cache_len)
        for layer, (k_cache, v_cache) in zip(self.layers, kv_caches):
            hidden = layer.forward_paged_decode(
                hidden,
                cos,
                sin,
                k_cache,
                v_cache,
                cache_seqlens,
                block_table,
            )
        return self.norm(hidden)


class CausalLM(nn.Module):
    """
    Complete causal language model: transformer + LM head.

    The LM head may be tied with the embedding (Qwen3-4B) or separate.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = TransformerModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def set_paged_attention_ops(self, ops: PagedAttentionOps) -> None:
        """Install one shared paged backend on every attention layer."""
        for layer in self.model.layers:
            layer.self_attn.set_paged_ops(ops)

    def set_paged_decode_ops(self, ops: PagedDecodeOps) -> None:
        """Install one shared tensor execution policy on every layer."""
        for layer in self.model.layers:
            layer.set_paged_decode_ops(ops)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        rope_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        Returns:
            logits:        (batch, seq_len, vocab_size)
            new_kv_caches: per-layer KV caches
        """
        hidden, new_kv_caches = self.model(
            input_ids, position_ids, kv_caches, attention_mask, rope_cache_len
        )
        return self._project_logits(hidden), new_kv_caches

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the unchanged LM head to contiguous or paged hidden states."""
        if self.config.tie_word_embeddings:
            return F.linear(hidden, self.model.embed_tokens.weight)
        return self.lm_head(hidden)

    def forward_paged_prefill(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        slot_mapping: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Write every prompt K/V but project only each request's final token."""
        hidden = self.model.forward_paged_prefill(
            input_ids,
            position_ids,
            kv_caches,
            slot_mapping,
            cu_seqlens,
            max_seqlen,
        )
        # Each request samples from the final token in its packed segment.
        #[0, 3, 8]->[2, 7]
        # Select the final logits for each request.
        # Every prompt hidden state is required to build K/V, but serving only
        # samples after the final token of each packed request. Select before
        # the large vocabulary projection to avoid materializing unused logits.
        last_token_indices = cu_seqlens[1:].to(torch.long) - 1
        final_hidden = hidden.index_select(0, last_token_indices)
        return self._project_logits(final_hidden)

    def forward_paged_prefill_suffix(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        slot_mapping: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        block_table: torch.Tensor,
        sample_indices: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> torch.Tensor:
        """Project logits only for suffixes that complete their prompts."""
        hidden = self.model.forward_paged_prefill_suffix(
            input_ids,
            position_ids,
            kv_caches,
            slot_mapping,
            cu_seqlens_q,
            cu_seqlens_k,
            block_table,
            max_seqlen_q,
            max_seqlen_k,
        )
        completed_hidden = hidden.index_select(0, sample_indices)
        return self._project_logits(completed_hidden)

    def forward_paged_decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        rope_cache_len: int,
    ) -> torch.Tensor:
        """Return next-token logits after in-place paged KV append."""
        hidden = self.model.forward_paged_decode(
            input_ids,
            position_ids,
            kv_caches,
            cache_seqlens,
            block_table,
            rope_cache_len,
        )
        return self._project_logits(hidden)


# ── Weight loading ──────────────────────────────────────────────────────


def require_local_model_dir(model_path: str) -> Path:
    """Return an existing checkpoint directory; MiniEngine never downloads models."""
    local_path = Path(model_path).expanduser()
    if not local_path.is_dir():
        raise FileNotFoundError(
            "MiniEngine only supports an existing local model directory; "
            f"got {model_path!r}."
        )
    return local_path


def load_weights(
    model: CausalLM,
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> None:
    """
    Load weights from a local safetensors checkpoint directory.

    Model downloads and Hugging Face cache lookup are intentionally unsupported.
    Handles both single-file and sharded checkpoints. Weight names in the
    checkpoint match our module hierarchy exactly (by design), so we can use
    load_state_dict() directly.
    """
    from safetensors.torch import load_file

    local_path = require_local_model_dir(model_path)
    logger.info("Loading model files directly from local directory %s …", local_path)

    # Gather all safetensor shard files
    st_files = sorted(local_path.glob("model*.safetensors"))
    if not st_files:
        # Fallback: some repos use a single "model.safetensors"
        st_files = sorted(local_path.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No safetensors files in {local_path}")

    logger.info("Loading %d safetensors shard(s) …", len(st_files))

    # Cast model to target dtype on CPU first so load_state_dict doesn't
    # create float32 copies (important for large models on limited VRAM)
    model.to(dtype=dtype)

    # Merge all shards into one state dict
    state_dict: dict[str, torch.Tensor] = {}
    for f in st_files:
        shard = load_file(str(f), device="cpu")
        state_dict.update(shard)
        del shard

    # Cast to target dtype
    for key in state_dict:
        state_dict[key] = state_dict[key].to(dtype=dtype)

    # Drop keys the model does not expect
    # (e.g. rotary_emb.inv_freq if present in checkpoint)
    model_keys = set(model.state_dict().keys())
    extra = set(state_dict.keys()) - model_keys
    for key in extra:
        del state_dict[key]
    tied_head_key = "lm_head.weight"
    if model.config.tie_word_embeddings and tied_head_key in extra:
        logger.info(
            "Using tied input/output embeddings; ignored duplicate checkpoint key: %s",
            tied_head_key,
        )
        extra.remove(tied_head_key)
    if extra:
        logger.info("Skipped %d unexpected checkpoint keys", len(extra))

    # Handle tied embeddings: if lm_head.weight is expected but not in checkpoint
    if "lm_head.weight" in model_keys and "lm_head.weight" not in state_dict:
        logger.info("Tying lm_head.weight to embed_tokens.weight")
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    del state_dict  # free CPU memory before GPU transfer
    if missing:
        logger.warning("Missing keys after load: %s", missing)
    if unexpected:
        logger.warning("Unexpected keys after load: %s", unexpected)

    # Move to target device
    model.to(device=device)
    logger.info("Weights loaded — %d parameters on %s (%s)", sum(p.numel() for p in model.parameters()), device, dtype)
