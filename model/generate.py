from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp

from .config import ModelConfig
from .layers import precompute_rope_freqs
from .transformer import decode_step, prefill


def sample_next_token(
    logits: jax.Array,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """Sample the next token ID for each sequence in the batch.

    Args:
        logits: Unnormalized logits of shape [B, vocab_size].
        rng_key: JAX PRNG key.
        temperature: Sampling temperature. If <= 0.0, perform greedy argmax.
        top_k: If > 0 (and temperature > 0), restrict sampling to the top-k logits.

    Returns:
        Sampled token IDs of shape [B] (int32).
    """
    # BEGIN Part 5.1
    if temperature <= 0.0:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)

    logits = logits.astype(jnp.float32) / temperature
    if 0 < top_k < logits.shape[-1]:
        top_logits, top_indices = jax.lax.top_k(logits, top_k)
        samples = jax.random.categorical(rng_key, top_logits, axis=-1)
        tokens = jnp.take_along_axis(top_indices, samples[:, None], axis=-1)[:, 0]
    else:
        tokens = jax.random.categorical(rng_key, logits, axis=-1)
    return tokens.astype(jnp.int32)
    # END Part 5.1


@functools.partial(
    jax.jit,
    static_argnames=("config", "max_new_tokens", "temperature", "top_k"),
)
def generate(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_new_tokens: int,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """End-to-end JIT-compiled prefill + jax.lax.scan batched decode.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig (static).
        max_new_tokens: Number of new tokens to generate (static, >= 1).
        rng_key: JAX PRNG key.
        temperature: Sampling temperature (static; <= 0.0 for greedy).
        top_k: Top-k cutoff (static; 0 disables top-k filtering).

    Returns:
        Generated token IDs of shape [B, max_new_tokens] (int32), excluding the prompt.
    """
    # BEGIN Part 5.2
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if prompt_ids.shape[1] < 1:
        raise ValueError("prompt_ids must contain at least one token per sequence")

    prompt_len = prompt_ids.shape[1]
    max_seq_len = prompt_len + max_new_tokens
    cos, sin = precompute_rope_freqs(max_seq_len, config.head_dim, config.rope_theta)
    logits, cache, valid_mask, positions = prefill(
        params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin
    )
    rng_key, sample_key = jax.random.split(rng_key)
    first_token = sample_next_token(logits[:, -1, :], sample_key, temperature, top_k)
    if max_new_tokens == 1:
        return first_token[:, None]

    def scan_step(carry, cache_index):
        cache, valid_mask, positions, token, key = carry
        logits, cache, valid_mask = decode_step(
            params, token[:, None], positions, cache, valid_mask, cache_index, cos, sin, config
        )
        key, sample_key = jax.random.split(key)
        next_token = sample_next_token(logits[:, 0, :], sample_key, temperature, top_k)
        return (cache, valid_mask, positions + 1, next_token, key), next_token

    initial_state = (cache, valid_mask, positions, first_token, rng_key)
    _, tokens = jax.lax.scan(
        scan_step,
        initial_state,
        jnp.arange(prompt_len, prompt_len + max_new_tokens - 1, dtype=jnp.int32),
    )
    return jnp.concatenate((first_token[:, None], tokens.T), axis=1)
    # END Part 5.2
