"""CPU NumPy reference tests verifying the exact math fused inside csrc/megakernel.cu."""

from __future__ import annotations

import numpy as np


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(eps))
    return (x * inv_rms * w).astype(np.float32)


def apply_rope(vec: np.ndarray, n_heads: int, head_dim: int, pos: int, theta: float = 10000.0) -> np.ndarray:
    out = vec.reshape(n_heads, head_dim).copy()
    half = head_dim // 2
    j = np.arange(half, dtype=np.float32)
    freqs = 1.0 / (np.float32(theta) ** ((2.0 * j) / np.float32(head_dim)))
    angles = np.float32(pos) * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    v0 = out[:, :half]
    v1 = out[:, half:]
    out[:, :half] = v0 * c - v1 * s
    out[:, half:] = v1 * c + v0 * s
    return out.reshape(-1).astype(np.float32)


def gqa_attention_standard(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
) -> np.ndarray:
    q_h = q.reshape(n_heads, head_dim)
    k_t = k_cache[:seq_len].reshape(seq_len, n_kv_heads, head_dim)
    v_t = v_cache[:seq_len].reshape(seq_len, n_kv_heads, head_dim)
    group = n_heads // n_kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    out = np.zeros((n_heads, head_dim), dtype=np.float32)
    for h in range(n_heads):
        kv_h = h // group
        scores = (k_t[:, kv_h, :] @ q_h[h]) * scale
        scores = scores - np.max(scores)
        probs = np.exp(scores)
        probs = probs / np.sum(probs)
        out[h] = probs @ v_t[:, kv_h, :]
    return out.reshape(-1).astype(np.float32)


def gqa_attention_warp_online(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    num_warps: int = 8,
) -> np.ndarray:
    """Exact mirror of Stage 2 warp-level online-softmax reduction in csrc/megakernel.cu."""
    q_h = q.reshape(n_heads, head_dim)
    k_t = k_cache[:seq_len].reshape(seq_len, n_kv_heads, head_dim)
    v_t = v_cache[:seq_len].reshape(seq_len, n_kv_heads, head_dim)
    group = n_heads // n_kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    out = np.zeros((n_heads, head_dim), dtype=np.float32)

    for h in range(n_heads):
        kv_h = h // group
        smem_m = np.full(num_warps, -1e30, dtype=np.float32)
        smem_l = np.zeros(num_warps, dtype=np.float32)
        smem_acc = np.zeros((num_warps, head_dim), dtype=np.float32)

        for w in range(num_warps):
            m_w = np.float32(-1e30)
            l_w = np.float32(0.0)
            acc = np.zeros(head_dim, dtype=np.float32)
            for t in range(w, seq_len, num_warps):
                score = np.float32(np.dot(q_h[h], k_t[t, kv_h])) * scale
                m_new = np.maximum(m_w, score)
                alpha = np.exp(m_w - m_new) if l_w > 0.0 else np.float32(0.0)
                beta = np.exp(score - m_new)
                l_w = l_w * alpha + beta
                acc = acc * alpha + beta * v_t[t, kv_h]
                m_w = m_new
            smem_m[w] = m_w
            smem_l[w] = l_w
            smem_acc[w] = acc

        active = smem_l > 0.0
        m_global = np.max(smem_m[active])
        weights = np.where(active, np.exp(smem_m - m_global), np.float32(0.0))
        l_global = np.sum(smem_l * weights)
        out[h] = (weights[:, None] * smem_acc).sum(axis=0) / l_global
    return out.reshape(-1).astype(np.float32)


def llama_decode_layer_ref(
    x: np.ndarray,
    weights: dict[str, np.ndarray],
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    pos: int,
    eps: float = 1e-5,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    x_norm = rmsnorm(x, weights["norm1_w"], eps)
    q = apply_rope(weights["wq"] @ x_norm, n_heads, head_dim, pos, rope_theta)
    k = apply_rope(weights["wk"] @ x_norm, n_kv_heads, head_dim, pos, rope_theta)
    v = (weights["wv"] @ x_norm).astype(np.float32)
    k_cache[pos] = k
    v_cache[pos] = v

    attn_out = gqa_attention_warp_online(
        q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, pos + 1
    )
    x = (x + weights["wo"] @ attn_out).astype(np.float32)

    x_norm2 = rmsnorm(x, weights["norm2_w"], eps)
    gate = (weights["w_gate"] @ x_norm2).astype(np.float32)
    up = (weights["w_up"] @ x_norm2).astype(np.float32)
    ffn_act = (gate / (1.0 + np.exp(-gate))) * up
    x = (x + weights["w_down"] @ ffn_act).astype(np.float32)
    return x


def test_warp_online_softmax_matches_standard_across_seq_lens():
    rng = np.random.default_rng(42)
    n_heads, n_kv_heads, head_dim = 8, 2, 64
    for seq_len in (1, 3, 8, 17, 64):
        q = rng.standard_normal(n_heads * head_dim).astype(np.float32)
        k = rng.standard_normal((seq_len, n_kv_heads * head_dim)).astype(np.float32)
        v = rng.standard_normal((seq_len, n_kv_heads * head_dim)).astype(np.float32)
        ref = gqa_attention_standard(q, k, v, n_heads, n_kv_heads, head_dim, seq_len)
        online = gqa_attention_warp_online(q, k, v, n_heads, n_kv_heads, head_dim, seq_len)
        max_err = float(np.max(np.abs(ref - online)))
        assert max_err < 1e-5, f"seq_len={seq_len} max_err={max_err}"


def test_multilayer_llama_decode_reference_numerical_stability():
    rng = np.random.default_rng(7)
    H, I, n_heads, n_kv_heads, head_dim = 256, 512, 8, 4, 32
    kv_dim = n_kv_heads * head_dim
    num_layers = 4
    max_seq = 16

    x = rng.standard_normal(H).astype(np.float32) * 0.1
    k_cache = rng.standard_normal((num_layers, max_seq, kv_dim)).astype(np.float32) * 0.1
    v_cache = rng.standard_normal((num_layers, max_seq, kv_dim)).astype(np.float32) * 0.1

    scale = np.float32(1.0 / np.sqrt(H))
    layers = [
        {
            "norm1_w": np.ones(H, dtype=np.float32),
            "wq": rng.standard_normal((H, H)).astype(np.float32) * scale,
            "wk": rng.standard_normal((kv_dim, H)).astype(np.float32) * scale,
            "wv": rng.standard_normal((kv_dim, H)).astype(np.float32) * scale,
            "wo": rng.standard_normal((H, H)).astype(np.float32) * scale,
            "norm2_w": np.ones(H, dtype=np.float32),
            "w_gate": rng.standard_normal((I, H)).astype(np.float32) * scale,
            "w_up": rng.standard_normal((I, H)).astype(np.float32) * scale,
            "w_down": rng.standard_normal((H, I)).astype(np.float32) * np.float32(1.0 / np.sqrt(I)),
        }
        for _ in range(num_layers)
    ]

    for l in range(num_layers):
        x = llama_decode_layer_ref(x, layers[l], k_cache[l], v_cache[l], n_heads, n_kv_heads, head_dim, pos=5)
    assert np.all(np.isfinite(x))
    assert x.shape == (H,)
