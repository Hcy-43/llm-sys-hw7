from __future__ import annotations

import jax
import jax.numpy as jnp


def precompute_rope_freqs(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    """Precompute RoPE cosine and sine tables in float32.

    Returns:
        (cos, sin), each of shape [max_seq_len, head_dim // 2] in float32.
    """
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / head_dim))
    positions = jnp.arange(max_seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    return jnp.cos(angles), jnp.sin(angles)


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Root Mean Square Layer Normalization.

    Args:
        x: Input activations of shape [..., d_model].
        weight: Scale parameter of shape [d_model].
        eps: Small constant for numerical stability.

    Returns:
        Normalized activations of shape [..., d_model] with the same dtype as `x`.

    Constraints:
        Accumulate normalization in float32 and cast back to `x.dtype` (preserving bfloat16).
    """
    # BEGIN Part 1.1
    x_f32 = x.astype(jnp.float32)
    mean_square = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    normalized = x_f32 * jax.lax.rsqrt(mean_square + eps)
    return (normalized * weight.astype(jnp.float32)).astype(x.dtype)
    # END Part 1.1


def apply_rope(
    x: jax.Array,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    """Apply Rotary Position Embeddings (rotate-half convention) to Q or K.

    Args:
        x: Tensor of shape [B, T, H, head_dim].
        positions: Integer token positions of shape [B, T] (int32).
        cos: Precomputed cosines of shape [max_seq_len, head_dim // 2] (float32).
        sin: Precomputed sines of shape [max_seq_len, head_dim // 2] (float32).

    Returns:
        Rotated tensor of shape [B, T, H, head_dim] with the same dtype as `x`.

    Constraints:
        Compute rotation in float32; preserve `x.dtype`, vector norms, and
        relative-position inner products.
    """
    # BEGIN Part 1.2
    first, second = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    c = cos[positions].astype(jnp.float32)[:, :, None, :]
    s = sin[positions].astype(jnp.float32)[:, :, None, :]
    rotated = jnp.concatenate((first * c - second * s, first * s + second * c), axis=-1)
    return rotated.astype(x.dtype)
    # END Part 1.2


def swiglu_mlp(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
    """SwiGLU feed-forward network: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down.

    Args:
        x: Input activations of shape [B, T, d_model].
        w_gate: Gate projection of shape [d_model, d_ff].
        w_up: Up projection of shape [d_model, d_ff].
        w_down: Down projection of shape [d_ff, d_model].

    Returns:
        Output activations of shape [B, T, d_model].
    """
    # BEGIN Part 1.3
    gate = jax.nn.silu(x @ w_gate)
    return (gate * (x @ w_up)) @ w_down
    # END Part 1.3
