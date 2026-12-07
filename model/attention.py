from __future__ import annotations

import jax
import jax.numpy as jnp


def make_attention_mask(
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    query_len: int,
) -> jax.Array:
    """Build a combined causal + valid-token boolean attention mask.

    Args:
        cache_valid_mask: Boolean mask of shape [B, max_seq_len] indicating which
            KV cache slots hold valid (non-pad, already-written) tokens.
        cache_index: Scalar int32 starting cache slot of the current queries.
        query_len: Static Python int T (number of query tokens in this step).

    Returns:
        Boolean attention mask of shape [B, 1, query_len, max_seq_len] where
        entry (b, 0, t, s) is True iff `cache_valid_mask[b, s]` is True and
        `s <= cache_index + t`.
    """
    # BEGIN Part 3.1
    key_slots = jnp.arange(cache_valid_mask.shape[1])
    query_slots = cache_index + jnp.arange(query_len)
    causal_mask = key_slots[None, :] <= query_slots[:, None]
    return cache_valid_mask.astype(jnp.bool_)[:, None, None, :] & causal_mask[None, None, :, :]
    # END Part 3.1


def gqa_attention(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    attn_mask: jax.Array,
) -> jax.Array:
    """Grouped-Query Attention over a static-shape KV cache.

    Args:
        q: Query tensor of shape [B, T, n_heads, head_dim].
        k_cache: Key cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        v_cache: Value cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len] (True = attend).

    Returns:
        Attention output of shape [B, T, n_heads, head_dim] with dtype `q.dtype`.

    Constraints:
        - Group query heads so each KV head serves `n_heads // n_kv_heads` query heads
          without copying `k_cache` or `v_cache`.
        - Compute attention scores and softmax in float32.
        - Masked-out slots must have zero effect on outputs, and all-masked query rows
          (from left-padding) must produce finite values (no NaN/Inf).
    """
    # BEGIN Part 3.2
    batch_size, query_len, n_heads, head_dim = q.shape
    n_kv_heads = k_cache.shape[2]
    n_groups = n_heads // n_kv_heads
    # Share each KV head across its query group without repeating the KV cache.
    grouped_q = q.astype(jnp.float32).reshape(
        batch_size, query_len, n_kv_heads, n_groups, head_dim
    )
    scores = jnp.einsum("bthgd,bshd->bhgts", grouped_q, k_cache.astype(jnp.float32))
    scores = scores * (head_dim ** -0.5)
    mask = attn_mask[:, :, None, :, :]
    # All-masked padding rows use uniform attention, matching the golden fixtures.
    # A finite sentinel avoids the NaNs that softmax([-inf, ...]) would produce.
    scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
    weights = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bhgts,bshd->bthgd", weights, v_cache.astype(jnp.float32))
    return out.reshape(batch_size, query_len, n_heads, head_dim).astype(q.dtype)
    # END Part 3.2
