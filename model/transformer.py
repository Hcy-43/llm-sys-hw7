from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .attention import gqa_attention, make_attention_mask
from .config import LayerKVCache, ModelConfig, ModelKVCache
from .kv_cache import init_kv_cache, update_kv_cache
from .layers import apply_rope, rms_norm, swiglu_mlp


def transformer_block(
    x: jax.Array,
    layer_params: dict[str, jax.Array],
    layer_cache: LayerKVCache,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cache_index: jax.Array | int,
    attn_mask: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, LayerKVCache]:
    """Run one pre-norm LLaMA Transformer block with KV cache update.

    Args:
        x: Hidden states of shape [B, T, d_model].
        layer_params: Dictionary of weights for this layer.
        layer_cache: Existing LayerKVCache for this layer.
        positions: Token RoPE positions of shape [B, T] (int32).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        cache_index: Scalar int32 start offset in the KV cache.
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len].
        config: ModelConfig.

    Returns:
        (out, new_layer_cache) where `out` has shape [B, T, d_model].
    """
    # BEGIN Part 4.1
    batch_size, query_len, _ = x.shape
    normed = rms_norm(x, layer_params["attn_norm"], config.rms_norm_eps)
    q = (normed @ layer_params["w_q"]).reshape(
        batch_size, query_len, config.n_heads, config.head_dim
    )
    k = (normed @ layer_params["w_k"]).reshape(
        batch_size, query_len, config.n_kv_heads, config.head_dim
    )
    v = (normed @ layer_params["w_v"]).reshape(
        batch_size, query_len, config.n_kv_heads, config.head_dim
    )
    q = apply_rope(q, positions, cos, sin)
    k = apply_rope(k, positions, cos, sin)
    new_cache = update_kv_cache(layer_cache, k, v, cache_index)
    attn_out = gqa_attention(q, new_cache.k, new_cache.v, attn_mask)
    x = x + attn_out.reshape(batch_size, query_len, config.d_model) @ layer_params["w_o"]
    normed = rms_norm(x, layer_params["mlp_norm"], config.rms_norm_eps)
    x = x + swiglu_mlp(
        normed, layer_params["w_gate"], layer_params["w_up"], layer_params["w_down"]
    )
    return x, new_cache
    # END Part 4.1


def prefill(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_seq_len: int,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, ModelKVCache, jax.Array, jax.Array]:
    """Run the compute-bound prefill phase over a left-padded prompt batch.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig.
        max_seq_len: Static maximum sequence length for the KV cache.
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].

    Returns:
        logits: Output logits of shape [B, P, vocab_size].
        cache: Populated ModelKVCache with prompts written to slots [0, P).
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        next_positions: True RoPE position for the first decode token, shape [B, 1] (int32).

    Constraints:
        - Support left-padded prompts: real tokens of sequence b receive RoPE positions
          0, 1, ..., L_b - 1 (pad tokens receive 0), and `next_positions[b, 0] == L_b`.
        - Support both tied (`embed_tokens.T`) and untied (`lm_head`) output projections.
    """
    # BEGIN Part 4.2
    batch_size, prompt_len = prompt_ids.shape
    prompt_mask = prompt_mask.astype(jnp.bool_)
    token_counts = jnp.cumsum(prompt_mask, axis=1, dtype=jnp.int32)
    positions = jnp.where(prompt_mask, token_counts - 1, 0)
    next_positions = jnp.sum(prompt_mask, axis=1, keepdims=True, dtype=jnp.int32)
    cache_valid_mask = jnp.zeros((batch_size, max_seq_len), dtype=jnp.bool_)
    cache_valid_mask = cache_valid_mask.at[:, :prompt_len].set(prompt_mask)
    attn_mask = make_attention_mask(cache_valid_mask, 0, prompt_len)

    x = params["embed_tokens"][prompt_ids]
    cache = init_kv_cache(config, batch_size, max_seq_len, dtype=x.dtype)
    new_cache = []
    for layer_params, layer_cache in zip(params["layers"], cache):
        x, layer_cache = transformer_block(
            x, layer_params, layer_cache, positions, cos, sin, 0, attn_mask, config
        )
        new_cache.append(layer_cache)

    x = rms_norm(x, params["final_norm"], config.rms_norm_eps)
    lm_head = params["embed_tokens"].T if config.tie_word_embeddings else params["lm_head"]
    logits = x @ lm_head
    return logits, tuple(new_cache), cache_valid_mask, next_positions
    # END Part 4.2


def decode_step(
    params: dict[str, Any],
    token_ids: jax.Array,
    positions: jax.Array,
    cache: ModelKVCache,
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    cos: jax.Array,
    sin: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, ModelKVCache, jax.Array]:
    """Run one memory-bandwidth-bound autoregressive decode step (T = 1).

    Args:
        params: Model parameter PyTree.
        token_ids: Current input token IDs of shape [B, 1] (int32).
        positions: Per-sequence true RoPE positions of shape [B, 1] (int32).
        cache: Current ModelKVCache.
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        cache_index: Scalar int32 write slot in the KV cache (P + step).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        config: ModelConfig.

    Returns:
        logits: Next-token logits of shape [B, 1, vocab_size].
        new_cache: Updated ModelKVCache.
        new_cache_valid_mask: Updated boolean mask of shape [B, max_seq_len].

    Constraints:
        Marks column `cache_index` valid, writes single-token K/V at `cache_index`,
        and must trace only once under `@jax.jit` across consecutive decode steps.
    """
    # BEGIN Part 4.3
    new_valid_mask = cache_valid_mask.at[:, cache_index].set(True)
    attn_mask = make_attention_mask(new_valid_mask, cache_index, 1)
    x = params["embed_tokens"][token_ids]
    new_cache = []
    for layer_params, layer_cache in zip(params["layers"], cache):
        x, layer_cache = transformer_block(
            x, layer_params, layer_cache, positions, cos, sin, cache_index, attn_mask, config
        )
        new_cache.append(layer_cache)

    x = rms_norm(x, params["final_norm"], config.rms_norm_eps)
    lm_head = params["embed_tokens"].T if config.tie_word_embeddings else params["lm_head"]
    logits = x @ lm_head
    return logits, tuple(new_cache), new_valid_mask
    # END Part 4.3
