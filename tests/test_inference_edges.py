"""Coverage for mixed precision and sampling/cache boundary cases."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import model


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_rms_norm_accumulates_in_float32(dtype):
    # Squaring these activations in float16 overflows; mixed-dtype weights must
    # not promote the returned activations to float32.
    x = jnp.asarray([[73.0, -107.0, 209.0, 301.0], [0.0, 0.0, 0.0, 0.0]], dtype=dtype)
    weight = jnp.asarray([0.8, 1.2, 1.0, 0.7], dtype=jnp.float32)
    x_f32 = np.asarray(x, dtype=np.float32)
    expected = x_f32 / np.sqrt(np.mean(x_f32 ** 2, axis=-1, keepdims=True) + 1e-6)
    expected = jnp.asarray(expected * np.asarray(weight), dtype=dtype)

    actual = model.rms_norm(x, weight)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_kv_cache_casts_updates_to_cache_dtype():
    cfg = model.ModelConfig(n_layers=1, d_model=8, n_heads=2, n_kv_heads=1)
    cache = model.init_kv_cache(cfg, 1, 5, dtype=jnp.bfloat16)[0]
    keys = jnp.full((1, 2, 1, 4), 1.234, dtype=jnp.float32)
    values = -keys

    updated = jax.jit(model.update_kv_cache)(cache, keys, values, jnp.int32(2))
    assert updated.k.dtype == updated.v.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(updated.k[:, 2:4]), np.asarray(keys.astype(jnp.bfloat16)))
    np.testing.assert_array_equal(np.asarray(updated.v[:, 2:4]), np.asarray(values.astype(jnp.bfloat16)))
    assert jnp.all(updated.k[:, :2] == 0) and jnp.all(updated.k[:, 4:] == 0)
    assert jnp.all(cache.k == 0) and jnp.all(cache.v == 0)


@pytest.mark.parametrize("n_heads,n_kv_heads", [(1, 1), (4, 1), (4, 4), (6, 2)])
def test_attention_head_grouping_in_bfloat16(n_heads, n_kv_heads):
    rng = np.random.default_rng(19)
    q = jnp.asarray(rng.normal(size=(1, 2, n_heads, 4)), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.normal(size=(1, 4, n_kv_heads, 4)), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.normal(size=(1, 4, n_kv_heads, 4)), dtype=jnp.bfloat16)
    mask = jnp.asarray([[[[False, True, False, False], [False, True, True, False]]]])

    # Independent per-head reference, including MHA and MQA special cases.
    q_f32, k_f32, v_f32 = (np.asarray(x, dtype=np.float32) for x in (q, k, v))
    expected = np.zeros(q.shape, dtype=np.float32)
    for t in range(2):
        slots = np.flatnonzero(np.asarray(mask[0, 0, t]))
        for head in range(n_heads):
            kv_head = head // (n_heads // n_kv_heads)
            scores = k_f32[0, slots, kv_head] @ q_f32[0, t, head] / 2.0
            weights = np.exp(scores - np.max(scores))
            weights /= weights.sum()
            expected[0, t, head] = weights @ v_f32[0, slots, kv_head]

    actual = jax.jit(model.gqa_attention)(q, k, v, mask)
    assert actual.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float32), expected, rtol=0.004, atol=0.004)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_bfloat16_cached_generation_matches_unpadded_recomputation(tie_word_embeddings):
    cfg = model.ModelConfig(
        vocab_size=16, n_layers=2, d_model=16, n_heads=4, n_kv_heads=1,
        d_ff=24, tie_word_embeddings=tie_word_embeddings,
    )
    params = model.init_model_params(cfg, jax.random.PRNGKey(31), dtype=jnp.bfloat16)
    prompts = [[3, 4, 5], [8], [1, 7]]
    prompt_ids, prompt_mask = model.left_pad_prompts(prompts, pad_to_multiple=4)
    max_new = 4
    generated = model.generate(params, prompt_ids, prompt_mask, cfg, max_new, jax.random.PRNGKey(0))

    cos, sin = model.precompute_rope_freqs(prompt_ids.shape[1] + max_new, cfg.head_dim)
    _, cache, valid_mask, positions = model.prefill(
        params, prompt_ids, prompt_mask, cfg, prompt_ids.shape[1] + max_new, cos, sin
    )
    np.testing.assert_array_equal(np.asarray(positions[:, 0]), [3, 1, 2])
    np.testing.assert_array_equal(np.asarray(valid_mask[:, :4]), np.asarray(prompt_mask))
    assert not jnp.any(valid_mask[:, 4:])
    assert all(layer.k.dtype == layer.v.dtype == jnp.bfloat16 for layer in cache)

    for batch_index, prompt in enumerate(prompts):
        ids = jnp.asarray([prompt], dtype=jnp.int32)
        expected = []
        for _ in range(max_new):
            logits, _, _, _ = model.prefill(
                params, ids, jnp.ones_like(ids, dtype=jnp.bool_), cfg, ids.shape[1], cos, sin
            )
            token = int(jnp.argmax(logits[0, -1]))
            expected.append(token)
            ids = jnp.concatenate((ids, jnp.asarray([[token]], dtype=jnp.int32)), axis=1)
        np.testing.assert_array_equal(np.asarray(generated[batch_index]), expected)


def test_sampling_top_k_boundaries():
    logits = jnp.asarray([[0.1, 0.7, -1.0, 0.3], [0.5, 0.2, 0.9, -0.4]], dtype=jnp.bfloat16)
    key = jax.random.PRNGKey(42)
    greedy = jnp.argmax(logits, axis=-1)
    np.testing.assert_array_equal(model.sample_next_token(logits, key, temperature=-1.0), greedy)
    np.testing.assert_array_equal(model.sample_next_token(logits, key, temperature=2.0, top_k=1), greedy)

    unrestricted = model.sample_next_token(logits, key, temperature=0.7)
    for top_k in (logits.shape[-1], logits.shape[-1] + 1):
        actual = model.sample_next_token(logits, key, temperature=0.7, top_k=top_k)
        assert actual.dtype == jnp.int32
        np.testing.assert_array_equal(actual, unrestricted)
