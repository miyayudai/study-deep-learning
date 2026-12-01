"""
common/transformer_language_models.py
=====================================
Section 12.3: Transformer Language Models
Bishop & Bishop (2024), Deep Learning: Foundations and Concepts

This module implements:
1. Decoder Transformers, Causal Masking & KV Cache (Section 12.3.1, Figures 12.15, 12.16):
   - Causal lower-triangular attention mask (-inf upper triangle -> exact 0.0 weights).
   - KVCache and step-by-step autoregressive decoding matching full-sequence logits.
   - End-to-end trainable GPTDecoderModel with analytical backpropagation + Adam.
2. Sampling Strategies (Section 12.3.2, Figure 12.17):
   - Greedy search, Temperature scaling (Eq 12.35), Top-k, Top-p (nucleus),
     and Beam search (Eq 12.34) with EOS handling and length normalization.
3. Encoder Transformers & Masked Language Modeling (Section 12.3.3, Figure 12.18):
   - Bidirectional EncoderTransformerBlock & trainable MaskedLanguageModel (BERT 15% masking).
4. Sequence-to-Sequence Transformers (Section 12.3.4, Figures 12.19, 12.20):
   - CrossAttention (Q from decoder, K/V from encoder Z) & trainable Seq2SeqTransformer.
5. Large Language Models & Low-Rank Adaptation (LoRA) (Section 12.3.5, Eq 12.36, Figure 12.21):
   - LoRALinear with exact analytical backward (dX, dA, dB), Adam adaptation, and weight merging.
6. Modern LLM Primitives (2024-2026):
   - RotaryPositionalEmbedding (RoPE) & GroupedQueryAttention (GQA / MQA).
7. Simulation-Driven High-Resolution Figure Reproductions (Figures 12.15 - 12.21).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .attention import (
    LayerNorm,
    MultiHeadAttention,
    ScaledDotProductAttention,
    TransformerMLP,
    sinusoidal_positional_encoding,
    softmax,
)
from .plot_utils import save_plot, setup_style


# =============================================================================
# 0. Helpers & Numerically Stable Primitives
# =============================================================================

def _resolve_rng(
    seed: int | np.random.Generator | None = None,
) -> np.random.Generator:
    """Resolve an int seed, Generator, or None into a NumPy Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax using the log-sum-exp trick."""
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _save_figure(fig: plt.Figure, filename_base: str, save_dir: str | None = None) -> None:
    """Save figure to Chapter 12 result directory and root result directory."""
    if save_dir is not None:
        save_plot(fig, os.path.join(save_dir, f"{filename_base}.png"))
        return

    repo_root = Path(__file__).resolve().parent.parent
    dir_ch12 = repo_root / "12" / "result"
    dir_root = repo_root / "result"
    dir_ch12.mkdir(parents=True, exist_ok=True)
    dir_root.mkdir(parents=True, exist_ok=True)

    save_plot(fig, str(dir_ch12 / f"{filename_base}.png"))
    save_plot(fig, str(dir_root / f"{filename_base}.png"))


def _layernorm_forward_cache(
    X: np.ndarray,
    ln: LayerNorm,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """LayerNorm forward pass returning normalized output and backward cache."""
    mu = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + ln.eps)
    X_hat = (X - mu) * inv_std
    Y = X_hat * ln.gamma + ln.beta
    return Y, {"X_hat": X_hat, "inv_std": inv_std}


def _layernorm_backward(
    dY: np.ndarray,
    cache: dict[str, np.ndarray],
    ln: LayerNorm,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact LayerNorm backward pass returning (dX, dgamma, dbeta)."""
    X_hat = cache["X_hat"]
    inv_std = cache["inv_std"]
    D = X_hat.shape[-1]

    dgamma = np.sum(dY * X_hat, axis=0)
    dbeta = np.sum(dY, axis=0)
    dX_hat = dY * ln.gamma

    sum1 = np.sum(dX_hat, axis=-1, keepdims=True)
    sum2 = np.sum(dX_hat * X_hat, axis=-1, keepdims=True)
    dX = (inv_std / D) * (D * dX_hat - sum1 - X_hat * sum2)
    return dX, dgamma, dbeta


# =============================================================================
# 1. KV Cache, Cross-Attention, Decoder & Encoder Blocks
# =============================================================================

class KVCache:
    """Key-Value Cache for fast O(N) incremental autoregressive Transformer decoding."""

    def __init__(self, num_layers: int = 1) -> None:
        self.num_layers = num_layers
        self._k: list[np.ndarray | None] = [None] * num_layers
        self._v: list[np.ndarray | None] = [None] * num_layers

    def reset(self) -> None:
        self._k = [None] * self.num_layers
        self._v = [None] * self.num_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        k = self._k[layer_idx]
        return 0 if k is None else int(k.shape[1])

    def append(
        self,
        layer_idx: int,
        k_step: np.ndarray,
        v_step: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Append step tensors (num_heads, 1, d_k/d_v) and return full cached (K, V)."""
        if self._k[layer_idx] is None:
            self._k[layer_idx] = k_step.copy()
            self._v[layer_idx] = v_step.copy()
        else:
            self._k[layer_idx] = np.concatenate([self._k[layer_idx], k_step], axis=1)
            self._v[layer_idx] = np.concatenate([self._v[layer_idx], v_step], axis=1)
        return self._k[layer_idx], self._v[layer_idx]  # type: ignore[return-value]


class CrossAttention:
    """Cross-Attention Layer (Section 12.3.4, Figure 12.19).

    Queries come from decoder representations (Y_dec),
    Keys and Values come from encoder representations (Z_enc).
    """

    def __init__(self, d_model: int, num_heads: int, seed: int | None = None) -> None:
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        rng = np.random.default_rng(seed)
        self.W_Q = rng.normal(0.0, 0.15, size=(num_heads, d_model, self.d_k))
        self.W_K = rng.normal(0.0, 0.15, size=(num_heads, d_model, self.d_k))
        self.W_V = rng.normal(0.0, 0.15, size=(num_heads, d_model, self.d_v))
        self.W_O = rng.normal(0.0, 0.15, size=(num_heads * self.d_v, d_model))

        self.attention = ScaledDotProductAttention(self.d_k)

    def forward_with_cache(
        self,
        Y_dec: np.ndarray,
        Z_enc: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Forward pass returning output, attention maps, and backward cache."""
        head_outputs = []
        head_attentions = []
        Qs, Ks, Vs = [], [], []

        for h in range(self.num_heads):
            Q_h = Y_dec @ self.W_Q[h]
            K_h = Z_enc @ self.W_K[h]
            V_h = Z_enc @ self.W_V[h]
            H_h, A_h = self.attention.forward(Q_h, K_h, V_h, mask=mask)
            head_outputs.append(H_h)
            head_attentions.append(A_h)
            Qs.append(Q_h)
            Ks.append(K_h)
            Vs.append(V_h)

        H_concat = np.concatenate(head_outputs, axis=-1)
        Y_out = H_concat @ self.W_O
        all_A = np.stack(head_attentions, axis=0)
        cache = {
            "Y_dec": Y_dec,
            "Z_enc": Z_enc,
            "Qs": Qs,
            "Ks": Ks,
            "Vs": Vs,
            "As": head_attentions,
            "H_concat": H_concat,
        }
        return Y_out, all_A, cache

    def forward(
        self,
        Y_dec: np.ndarray,
        Z_enc: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Y_dec: (T_dec, d_model), Z_enc: (T_enc, d_model)."""
        Y_out, all_A, _ = self.forward_with_cache(Y_dec, Z_enc, mask=mask)
        return Y_out, all_A

    def backward(
        self,
        dY_out: np.ndarray,
        cache: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Analytical backward pass through Multi-Head Cross-Attention."""
        Y_dec = cache["Y_dec"]
        Z_enc = cache["Z_enc"]
        H_concat = cache["H_concat"]

        dW_O = H_concat.T @ dY_out
        dH_concat = dY_out @ self.W_O.T

        dY_dec = np.zeros_like(Y_dec)
        dZ_enc = np.zeros_like(Z_enc)
        dW_Q = np.zeros_like(self.W_Q)
        dW_K = np.zeros_like(self.W_K)
        dW_V = np.zeros_like(self.W_V)

        scale = self.attention.scale
        for h in range(self.num_heads):
            dH_h = dH_concat[:, h * self.d_v : (h + 1) * self.d_v]
            Q_h = cache["Qs"][h]
            K_h = cache["Ks"][h]
            V_h = cache["Vs"][h]
            A_h = cache["As"][h]

            dA_h = dH_h @ V_h.T
            dV_h = A_h.T @ dH_h
            dS_h = A_h * (dA_h - np.sum(dA_h * A_h, axis=-1, keepdims=True))
            dQ_h = (dS_h @ K_h) * scale
            dK_h = (dS_h.T @ Q_h) * scale

            dW_Q[h] = Y_dec.T @ dQ_h
            dW_K[h] = Z_enc.T @ dK_h
            dW_V[h] = Z_enc.T @ dV_h

            dY_dec += dQ_h @ self.W_Q[h].T
            dZ_enc += dK_h @ self.W_K[h].T + dV_h @ self.W_V[h].T

        grads = {"W_Q": dW_Q, "W_K": dW_K, "W_V": dW_V, "W_O": dW_O}
        return dY_dec, dZ_enc, grads


def _self_attn_forward_with_cache(
    mha: MultiHeadAttention,
    X: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run MultiHeadAttention while preserving intermediates for analytical backprop."""
    head_outputs, head_attentions, Qs, Ks, Vs = [], [], [], [], []
    for h in range(mha.num_heads):
        Q_h = X @ mha.W_Q[h]
        K_h = X @ mha.W_K[h]
        V_h = X @ mha.W_V[h]
        H_h, A_h = mha.attention.forward(Q_h, K_h, V_h, mask=mask)
        head_outputs.append(H_h)
        head_attentions.append(A_h)
        Qs.append(Q_h)
        Ks.append(K_h)
        Vs.append(V_h)

    H_concat = np.concatenate(head_outputs, axis=-1)
    Y = H_concat @ mha.W_O
    all_A = np.stack(head_attentions, axis=0)
    cache = {"X": X, "Qs": Qs, "Ks": Ks, "Vs": Vs, "As": head_attentions, "H_concat": H_concat}
    return Y, all_A, cache


def _self_attn_backward(
    mha: MultiHeadAttention,
    dY: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact analytical backward pass through MultiHeadAttention."""
    X = cache["X"]
    H_concat = cache["H_concat"]
    dW_O = H_concat.T @ dY
    dH_concat = dY @ mha.W_O.T

    dX = np.zeros_like(X)
    dW_Q = np.zeros_like(mha.W_Q)
    dW_K = np.zeros_like(mha.W_K)
    dW_V = np.zeros_like(mha.W_V)
    scale = mha.attention.scale

    for h in range(mha.num_heads):
        dH_h = dH_concat[:, h * mha.d_v : (h + 1) * mha.d_v]
        Q_h, K_h, V_h, A_h = cache["Qs"][h], cache["Ks"][h], cache["Vs"][h], cache["As"][h]

        dA_h = dH_h @ V_h.T
        dV_h = A_h.T @ dH_h
        dS_h = A_h * (dA_h - np.sum(dA_h * A_h, axis=-1, keepdims=True))
        dQ_h = (dS_h @ K_h) * scale
        dK_h = (dS_h.T @ Q_h) * scale

        dW_Q[h] = X.T @ dQ_h
        dW_K[h] = X.T @ dK_h
        dW_V[h] = X.T @ dV_h

        dX += dQ_h @ mha.W_Q[h].T + dK_h @ mha.W_K[h].T + dV_h @ mha.W_V[h].T

    return dX, {"W_Q": dW_Q, "W_K": dW_K, "W_V": dW_V, "W_O": dW_O}


class _BaseTransformerBlock:
    """Shared self-attention + Post-LN + MLP implementation for Decoder and Encoder blocks."""

    def __init__(self, d_model: int, num_heads: int, seed: int | None = None) -> None:
        self.d_model = d_model
        self.num_heads = num_heads
        self.self_attn = MultiHeadAttention(d_model, num_heads, seed=seed)
        self.ln1 = LayerNorm(d_model)
        self.mlp = TransformerMLP(d_model, 4 * d_model, seed=seed)
        self.ln2 = LayerNorm(d_model)

    def _forward_block(
        self,
        X: np.ndarray,
        mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        Y, A, attn_cache = _self_attn_forward_with_cache(self.self_attn, X, mask=mask)
        Z_in = Y + X
        Z, ln1_cache = _layernorm_forward_cache(Z_in, self.ln1)

        a_mlp = Z @ self.mlp.W1 + self.mlp.b1
        h_mlp = np.maximum(0.0, a_mlp)
        mlp_out = h_mlp @ self.mlp.W2 + self.mlp.b2
        out_in = mlp_out + Z
        out, ln2_cache = _layernorm_forward_cache(out_in, self.ln2)

        cache = {
            "attn": attn_cache,
            "ln1": ln1_cache,
            "Z": Z,
            "a_mlp": a_mlp,
            "h_mlp": h_mlp,
            "ln2": ln2_cache,
        }
        return out, A, cache

    def _backward_block(
        self,
        dout: np.ndarray,
        cache: dict[str, Any],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        dout_in, dln2_g, dln2_b = _layernorm_backward(dout, cache["ln2"], self.ln2)

        dmlp_out = dout_in
        dZ_res = dout_in
        dh_mlp = dmlp_out @ self.mlp.W2.T
        da_mlp = dh_mlp * (cache["a_mlp"] > 0.0)
        dW2 = cache["h_mlp"].T @ dmlp_out
        db2 = np.sum(dmlp_out, axis=0)
        dW1 = cache["Z"].T @ da_mlp
        db1 = np.sum(da_mlp, axis=0)
        dZ = dZ_res + da_mlp @ self.mlp.W1.T

        dZ_in, dln1_g, dln1_b = _layernorm_backward(dZ, cache["ln1"], self.ln1)
        dX_attn, attn_grads = _self_attn_backward(self.self_attn, dZ_in, cache["attn"])
        dX = dZ_in + dX_attn

        grads = [
            attn_grads["W_Q"],
            attn_grads["W_K"],
            attn_grads["W_V"],
            attn_grads["W_O"],
            dln1_g,
            dln1_b,
            dW1,
            db1,
            dW2,
            db2,
            dln2_g,
            dln2_b,
        ]
        return dX, grads

    def parameters(self) -> list[np.ndarray]:
        return [
            self.self_attn.W_Q,
            self.self_attn.W_K,
            self.self_attn.W_V,
            self.self_attn.W_O,
            self.ln1.gamma,
            self.ln1.beta,
            self.mlp.W1,
            self.mlp.b1,
            self.mlp.W2,
            self.mlp.b2,
            self.ln2.gamma,
            self.ln2.beta,
        ]


class DecoderTransformerBlock(_BaseTransformerBlock):
    """Decoder Transformer Layer with Causal Self-Attention & KV-Cache Step (Figure 12.15)."""

    def forward_with_cache(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        T = X.shape[0]
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        return self._forward_block(X, mask=causal_mask)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out, A, _ = self.forward_with_cache(X)
        return out, A

    def forward_step(
        self,
        x_t: np.ndarray,
        kv_cache: KVCache,
        layer_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-token incremental decoding step using KVCache.

        Matches full-sequence ``forward(X)[0][t]`` to machine precision (<1e-12).
        """
        x_row = np.atleast_2d(x_t)  # (1, d_model)
        d_k = self.self_attn.d_k
        d_v = self.self_attn.d_v

        k_steps = np.stack([x_row @ self.self_attn.W_K[h] for h in range(self.num_heads)], axis=0)
        v_steps = np.stack([x_row @ self.self_attn.W_V[h] for h in range(self.num_heads)], axis=0)
        K_all, V_all = kv_cache.append(layer_idx, k_steps, v_steps)

        head_outputs = []
        head_attentions = []
        for h in range(self.num_heads):
            Q_h = x_row @ self.self_attn.W_Q[h]  # (1, d_k)
            H_h, A_h = self.self_attn.attention.forward(Q_h, K_all[h], V_all[h], mask=None)
            head_outputs.append(H_h)
            head_attentions.append(A_h)

        H_concat = np.concatenate(head_outputs, axis=-1)
        Y_t = H_concat @ self.self_attn.W_O
        Z_t = self.ln1.forward(Y_t + x_row)
        out_t = self.ln2.forward(self.mlp.forward(Z_t) + Z_t)
        return out_t, np.stack(head_attentions, axis=0)


class EncoderTransformerBlock(_BaseTransformerBlock):
    """Bidirectional Encoder Transformer Layer for BERT / Seq2Seq Encoders (Figure 12.18)."""

    def forward_with_cache(
        self,
        X: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return self._forward_block(X, mask=mask)

    def forward(
        self,
        X: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        out, A, _ = self._forward_block(X, mask=mask)
        return out, A


# =============================================================================
# 2. Trainable End-to-End Models (GPT Decoder, Masked LM, Seq2Seq)
# =============================================================================

class _AdamMixin:
    """Reusable Adam optimizer state for pure-NumPy Transformer models."""

    def _init_adam(self) -> None:
        self._adam_m = [np.zeros_like(p) for p in self.parameters()]  # type: ignore[attr-defined]
        self._adam_v = [np.zeros_like(p) for p in self.parameters()]  # type: ignore[attr-defined]
        self._adam_t = 0

    def update_adam(
        self,
        grads: list[np.ndarray],
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._adam_t += 1
        params = self.parameters()  # type: ignore[attr-defined]
        for i in range(len(params)):
            g = np.clip(grads[i], -5.0, 5.0)
            self._adam_m[i] = beta1 * self._adam_m[i] + (1.0 - beta1) * g
            self._adam_v[i] = beta2 * self._adam_v[i] + (1.0 - beta2) * (g ** 2)
            m_hat = self._adam_m[i] / (1.0 - beta1 ** self._adam_t)
            v_hat = self._adam_v[i] / (1.0 - beta2 ** self._adam_t)
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)


class GPTDecoderModel(_AdamMixin):
    """End-to-end trainable Autoregressive Decoder Transformer (Section 12.3.1, Figure 12.15)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 1,
        max_seq_len: int = 64,
        seed: int | None = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        rng = _resolve_rng(seed)
        self.token_embed = rng.normal(0.0, 0.25, size=(vocab_size, d_model))
        self.pe = sinusoidal_positional_encoding(max_seq_len, d_model)
        self.layers = [
            DecoderTransformerBlock(d_model, num_heads, seed=None if seed is None else seed + i)
            for i in range(num_layers)
        ]
        self.W_lm = rng.normal(0.0, np.sqrt(1.0 / d_model), size=(d_model, vocab_size))
        self.b_lm = np.zeros(vocab_size, dtype=np.float64)
        self._init_adam()

    def parameters(self) -> list[np.ndarray]:
        params = [self.token_embed, self.W_lm, self.b_lm]
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def forward_with_cache(
        self,
        token_ids: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
        ids = np.asarray(token_ids, dtype=np.int64)
        T = len(ids)
        X = self.token_embed[ids] + self.pe[:T]

        attentions: list[np.ndarray] = []
        layer_caches: list[dict[str, Any]] = []
        H = X
        for layer in self.layers:
            H, A, l_cache = layer.forward_with_cache(H)
            attentions.append(A)
            layer_caches.append(l_cache)

        logits = H @ self.W_lm + self.b_lm
        cache = {"ids": ids, "H": H, "layer_caches": layer_caches}
        return logits, attentions, cache

    def forward(
        self,
        token_ids: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        logits, attentions, _ = self.forward_with_cache(token_ids)
        return logits, attentions

    def forward_step(
        self,
        token_id: int,
        pos: int,
        kv_cache: KVCache,
    ) -> np.ndarray:
        """Incremental single-token forward pass at position `pos` using `KVCache`."""
        x_t = (self.token_embed[int(token_id)] + self.pe[pos])[None, :]
        h = x_t
        for layer_idx, layer in enumerate(self.layers):
            h, _ = layer.forward_step(h, kv_cache, layer_idx=layer_idx)
        return (h @ self.W_lm + self.b_lm)[0]

    def compute_loss_and_grads(
        self,
        input_ids: list[int] | np.ndarray,
        target_ids: list[int] | np.ndarray,
    ) -> tuple[float, list[np.ndarray]]:
        """Compute cross-entropy loss and exact analytical gradients."""
        logits, _, cache = self.forward_with_cache(input_ids)
        targets = np.asarray(target_ids, dtype=np.int64)
        T = len(targets)

        lp = log_softmax(logits, axis=-1)
        probs = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(T), targets]))

        dlogits = probs.copy()
        dlogits[np.arange(T), targets] -= 1.0
        dlogits /= T

        H = cache["H"]
        dW_lm = H.T @ dlogits
        db_lm = np.sum(dlogits, axis=0)
        dH = dlogits @ self.W_lm.T

        layer_grads_rev: list[list[np.ndarray]] = []
        for layer, l_cache in zip(reversed(self.layers), reversed(cache["layer_caches"])):
            dH, l_grads = layer._backward_block(dH, l_cache)
            layer_grads_rev.append(l_grads)

        d_token_embed = np.zeros_like(self.token_embed)
        np.add.at(d_token_embed, cache["ids"], dH)

        grads: list[np.ndarray] = [d_token_embed, dW_lm, db_lm]
        for l_grads in reversed(layer_grads_rev):
            grads.extend(l_grads)
        return loss, grads

    def fit(
        self,
        sequences: list[list[int]] | np.ndarray,
        epochs: int = 50,
        lr: float = 2e-2,
        seed: int | None = 42,
    ) -> list[float]:
        """Train autoregressive next-token prediction via Teacher Forcing."""
        rng = _resolve_rng(seed)
        seqs = [np.asarray(s, dtype=np.int64) for s in sequences]
        history: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(len(seqs))
            batch_grads: list[np.ndarray] | None = None
            losses = []
            for idx in perm:
                seq = seqs[int(idx)]
                loss, grads = self.compute_loss_and_grads(seq[:-1], seq[1:])
                losses.append(loss)
                if batch_grads is None:
                    batch_grads = [g.copy() for g in grads]
                else:
                    for j in range(len(grads)):
                        batch_grads[j] += grads[j]
            assert batch_grads is not None
            inv_n = 1.0 / len(seqs)
            for j in range(len(batch_grads)):
                batch_grads[j] *= inv_n
            self.update_adam(batch_grads, lr=lr)
            history.append(float(np.mean(losses)))
        return history

    def generate(
        self,
        prompt: list[int],
        max_new_tokens: int = 12,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 5,
        top_p: float = 0.9,
        use_kv_cache: bool = True,
        seed: int | np.random.Generator | None = 42,
    ) -> tuple[list[int], list[float]]:
        """Generate continuation tokens and step conditional probabilities."""
        rng = _resolve_rng(seed)
        seq = list(prompt)
        step_probs: list[float] = []

        if use_kv_cache:
            kv = KVCache(num_layers=self.num_layers)
            logits = None
            for pos, tok in enumerate(seq):
                logits = self.forward_step(tok, pos, kv)
        else:
            logits_all, _ = self.forward(seq)
            logits = logits_all[-1]

        for step in range(max_new_tokens):
            assert logits is not None
            probs = softmax(logits, axis=-1)
            if strategy == "greedy":
                nxt = TextGenerationSampler.greedy_search(logits)
            elif strategy == "temperature":
                nxt = TextGenerationSampler.sample_temperature(logits, temperature=temperature, seed=rng)
            elif strategy == "top_k":
                nxt = TextGenerationSampler.sample_top_k(logits, k=top_k, temperature=temperature, seed=rng)
            elif strategy == "top_p":
                nxt = TextGenerationSampler.sample_top_p(logits, p=top_p, temperature=temperature, seed=rng)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            step_probs.append(float(probs[nxt]))
            seq.append(nxt)

            if step < max_new_tokens - 1:
                if use_kv_cache:
                    logits = self.forward_step(nxt, len(seq) - 1, kv)
                else:
                    logits_all, _ = self.forward(seq)
                    logits = logits_all[-1]

        return seq, step_probs


class MaskedLanguageModel(_AdamMixin):
    """Bidirectional Encoder Transformer trained with Masked Language Modeling (Section 12.3.3)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 24,
        num_heads: int = 2,
        max_seq_len: int = 32,
        mask_token_id: int = 0,
        seed: int | None = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.mask_token_id = mask_token_id

        rng = _resolve_rng(seed)
        self.token_embed = rng.normal(0.0, 0.25, size=(vocab_size, d_model))
        self.pe = sinusoidal_positional_encoding(max_seq_len, d_model)
        self.encoder = EncoderTransformerBlock(d_model, num_heads, seed=seed)
        self.W_lm = rng.normal(0.0, np.sqrt(1.0 / d_model), size=(d_model, vocab_size))
        self.b_lm = np.zeros(vocab_size, dtype=np.float64)
        self._init_adam()

    def parameters(self) -> list[np.ndarray]:
        return [self.token_embed, self.W_lm, self.b_lm, *self.encoder.parameters()]

    def forward_with_cache(
        self,
        token_ids: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        ids = np.asarray(token_ids, dtype=np.int64)
        X = self.token_embed[ids] + self.pe[: len(ids)]
        H, A, enc_cache = self.encoder.forward_with_cache(X, mask=None)
        logits = H @ self.W_lm + self.b_lm
        return logits, A, {"ids": ids, "H": H, "enc_cache": enc_cache}

    def forward(self, token_ids: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, A, _ = self.forward_with_cache(token_ids)
        return logits, A

    def create_masked_input(
        self,
        seq: np.ndarray,
        rng: np.random.Generator,
        mask_prob: float = 0.20,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply BERT-style masking (80% [MASK], 10% random token, 10% unchanged)."""
        masked = seq.copy()
        mask_positions = rng.random(len(seq)) < mask_prob
        if not np.any(mask_positions):
            mask_positions[int(rng.integers(0, len(seq)))] = True
        for i in np.where(mask_positions)[0]:
            r = rng.random()
            if r < 0.8:
                masked[i] = self.mask_token_id
            elif r < 0.9:
                masked[i] = int(rng.integers(1, self.vocab_size))
        return masked, mask_positions

    def compute_loss_and_grads(
        self,
        masked_ids: np.ndarray,
        orig_ids: np.ndarray,
        mask_positions: np.ndarray,
    ) -> tuple[float, list[np.ndarray]]:
        logits, _, cache = self.forward_with_cache(masked_ids)
        idx = np.where(mask_positions)[0]
        lp = log_softmax(logits, axis=-1)
        probs = np.exp(lp)

        loss = float(-np.mean(lp[idx, orig_ids[idx]]))
        dlogits = np.zeros_like(logits)
        dlogits[idx] = probs[idx]
        dlogits[idx, orig_ids[idx]] -= 1.0
        dlogits /= len(idx)

        dW_lm = cache["H"].T @ dlogits
        db_lm = np.sum(dlogits, axis=0)
        dH = dlogits @ self.W_lm.T
        dX, enc_grads = self.encoder._backward_block(dH, cache["enc_cache"])

        d_token_embed = np.zeros_like(self.token_embed)
        np.add.at(d_token_embed, cache["ids"], dX)
        return loss, [d_token_embed, dW_lm, db_lm, *enc_grads]

    def fit(
        self,
        sequences: list[list[int]] | np.ndarray,
        epochs: int = 60,
        lr: float = 2e-2,
        seed: int | None = 42,
    ) -> list[float]:
        rng = _resolve_rng(seed)
        seqs = [np.asarray(s, dtype=np.int64) for s in sequences]
        history: list[float] = []

        for _ in range(epochs):
            batch_grads: list[np.ndarray] | None = None
            losses = []
            for seq in seqs:
                masked, m_pos = self.create_masked_input(seq, rng)
                loss, grads = self.compute_loss_and_grads(masked, seq, m_pos)
                losses.append(loss)
                if batch_grads is None:
                    batch_grads = [g.copy() for g in grads]
                else:
                    for j in range(len(grads)):
                        batch_grads[j] += grads[j]
            assert batch_grads is not None
            inv_n = 1.0 / len(seqs)
            for j in range(len(batch_grads)):
                batch_grads[j] *= inv_n
            self.update_adam(batch_grads, lr=lr)
            history.append(float(np.mean(losses)))
        return history


class Seq2SeqTransformer(_AdamMixin):
    """Trainable Encoder-Decoder Seq2Seq Transformer with Cross-Attention (Section 12.3.4)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 24,
        num_heads: int = 2,
        max_seq_len: int = 32,
        seed: int | None = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        rng = _resolve_rng(seed)
        self.token_embed = rng.normal(0.0, 0.25, size=(vocab_size, d_model))
        self.pe = sinusoidal_positional_encoding(max_seq_len, d_model)
        self.encoder = EncoderTransformerBlock(d_model, num_heads, seed=seed)
        self.decoder_self = DecoderTransformerBlock(d_model, num_heads, seed=seed)
        self.cross_attn = CrossAttention(d_model, num_heads, seed=seed)
        self.ln_cross = LayerNorm(d_model)
        self.dec_mlp = TransformerMLP(d_model, 4 * d_model, seed=seed)
        self.ln_out = LayerNorm(d_model)
        self.W_lm = rng.normal(0.0, np.sqrt(1.0 / d_model), size=(d_model, vocab_size))
        self.b_lm = np.zeros(vocab_size, dtype=np.float64)
        self._init_adam()

    def parameters(self) -> list[np.ndarray]:
        return [
            self.token_embed,
            self.W_lm,
            self.b_lm,
            *self.encoder.parameters(),
            *self.decoder_self.parameters(),
            self.cross_attn.W_Q,
            self.cross_attn.W_K,
            self.cross_attn.W_V,
            self.cross_attn.W_O,
            self.ln_cross.gamma,
            self.ln_cross.beta,
            self.dec_mlp.W1,
            self.dec_mlp.b1,
            self.dec_mlp.W2,
            self.dec_mlp.b2,
            self.ln_out.gamma,
            self.ln_out.beta,
        ]

    def forward_with_cache(
        self,
        src_ids: list[int] | np.ndarray,
        tgt_in_ids: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        src = np.asarray(src_ids, dtype=np.int64)
        tgt = np.asarray(tgt_in_ids, dtype=np.int64)

        X_src = self.token_embed[src] + self.pe[: len(src)]
        Z_enc, A_enc, enc_cache = self.encoder.forward_with_cache(X_src, mask=None)

        X_tgt = self.token_embed[tgt] + self.pe[: len(tgt)]
        Y_self, A_dec_self, dec_self_cache = self.decoder_self.forward_with_cache(X_tgt)

        C_out, A_cross, cross_cache = self.cross_attn.forward_with_cache(Y_self, Z_enc)
        Z_cross, ln_c_cache = _layernorm_forward_cache(C_out + Y_self, self.ln_cross)

        a_mlp = Z_cross @ self.dec_mlp.W1 + self.dec_mlp.b1
        h_mlp = np.maximum(0.0, a_mlp)
        mlp_out = h_mlp @ self.dec_mlp.W2 + self.dec_mlp.b2
        H_out, ln_o_cache = _layernorm_forward_cache(mlp_out + Z_cross, self.ln_out)

        logits = H_out @ self.W_lm + self.b_lm
        cache = {
            "src": src,
            "tgt": tgt,
            "Z_enc": Z_enc,
            "A_enc": A_enc,
            "A_dec_self": A_dec_self,
            "enc_cache": enc_cache,
            "dec_self_cache": dec_self_cache,
            "cross_cache": cross_cache,
            "ln_c_cache": ln_c_cache,
            "Z_cross": Z_cross,
            "a_mlp": a_mlp,
            "h_mlp": h_mlp,
            "ln_o_cache": ln_o_cache,
            "H_out": H_out,
        }
        return logits, A_cross, cache

    def forward(
        self,
        src_ids: list[int] | np.ndarray,
        tgt_in_ids: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        logits, A_cross, _ = self.forward_with_cache(src_ids, tgt_in_ids)
        return logits, A_cross

    def compute_loss_and_grads(
        self,
        src_ids: np.ndarray,
        tgt_in_ids: np.ndarray,
        tgt_out_ids: np.ndarray,
    ) -> tuple[float, list[np.ndarray]]:
        logits, _, cache = self.forward_with_cache(src_ids, tgt_in_ids)
        T = len(tgt_out_ids)
        lp = log_softmax(logits, axis=-1)
        probs = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(T), tgt_out_ids]))

        dlogits = probs.copy()
        dlogits[np.arange(T), tgt_out_ids] -= 1.0
        dlogits /= T

        dW_lm = cache["H_out"].T @ dlogits
        db_lm = np.sum(dlogits, axis=0)
        dH_out = dlogits @ self.W_lm.T

        d_out_in, dlno_g, dlno_b = _layernorm_backward(dH_out, cache["ln_o_cache"], self.ln_out)
        dh_mlp = d_out_in @ self.dec_mlp.W2.T
        da_mlp = dh_mlp * (cache["a_mlp"] > 0.0)
        d_mlp_W2 = cache["h_mlp"].T @ d_out_in
        d_mlp_b2 = np.sum(d_out_in, axis=0)
        d_mlp_W1 = cache["Z_cross"].T @ da_mlp
        d_mlp_b1 = np.sum(da_mlp, axis=0)
        dZ_cross = d_out_in + da_mlp @ self.dec_mlp.W1.T

        d_c_in, dlnc_g, dlnc_b = _layernorm_backward(dZ_cross, cache["ln_c_cache"], self.ln_cross)
        dY_cross, dZ_enc, cross_grads = self.cross_attn.backward(d_c_in, cache["cross_cache"])
        dY_self = d_c_in + dY_cross

        dX_tgt, dec_self_grads = self.decoder_self._backward_block(dY_self, cache["dec_self_cache"])
        dX_src, enc_grads = self.encoder._backward_block(dZ_enc, cache["enc_cache"])

        d_token_embed = np.zeros_like(self.token_embed)
        np.add.at(d_token_embed, cache["src"], dX_src)
        np.add.at(d_token_embed, cache["tgt"], dX_tgt)

        grads = [
            d_token_embed,
            dW_lm,
            db_lm,
            *enc_grads,
            *dec_self_grads,
            cross_grads["W_Q"],
            cross_grads["W_K"],
            cross_grads["W_V"],
            cross_grads["W_O"],
            dlnc_g,
            dlnc_b,
            d_mlp_W1,
            d_mlp_b1,
            d_mlp_W2,
            d_mlp_b2,
            dlno_g,
            dlno_b,
        ]
        return loss, grads

    def fit(
        self,
        src_seqs: list[list[int]] | np.ndarray,
        tgt_in_seqs: list[list[int]] | np.ndarray,
        tgt_out_seqs: list[list[int]] | np.ndarray,
        epochs: int = 80,
        lr: float = 2e-2,
        seed: int | None = 42,
    ) -> tuple[list[float], list[float]]:
        """Train Seq2Seq model and track epoch loss & token accuracy."""
        rng = _resolve_rng(seed)
        srcs = [np.asarray(s, dtype=np.int64) for s in src_seqs]
        t_ins = [np.asarray(s, dtype=np.int64) for s in tgt_in_seqs]
        t_outs = [np.asarray(s, dtype=np.int64) for s in tgt_out_seqs]

        losses_hist: list[float] = []
        acc_hist: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(len(srcs))
            batch_grads: list[np.ndarray] | None = None
            ep_losses = []
            ep_correct = 0
            ep_total = 0

            for idx in perm:
                i = int(idx)
                loss, grads = self.compute_loss_and_grads(srcs[i], t_ins[i], t_outs[i])
                ep_losses.append(loss)
                logits, _ = self.forward(srcs[i], t_ins[i])
                preds = np.argmax(logits, axis=-1)
                ep_correct += int(np.sum(preds == t_outs[i]))
                ep_total += len(t_outs[i])

                if batch_grads is None:
                    batch_grads = [g.copy() for g in grads]
                else:
                    for j in range(len(grads)):
                        batch_grads[j] += grads[j]

            assert batch_grads is not None
            inv_n = 1.0 / len(srcs)
            for j in range(len(batch_grads)):
                batch_grads[j] *= inv_n
            self.update_adam(batch_grads, lr=lr)
            losses_hist.append(float(np.mean(ep_losses)))
            acc_hist.append(ep_correct / max(1, ep_total))

        return losses_hist, acc_hist

    def greedy_decode(
        self,
        src_ids: list[int] | np.ndarray,
        bos_id: int,
        eos_id: int,
        max_len: int = 8,
    ) -> tuple[list[int], np.ndarray]:
        """Autoregressively decode output sequence and return final Cross-Attention weights."""
        tgt_in = [int(bos_id)]
        decoded: list[int] = []
        last_A = np.zeros((self.cross_attn.num_heads, 1, len(src_ids)))

        for _ in range(max_len):
            logits, A_cross = self.forward(src_ids, tgt_in)
            last_A = A_cross
            nxt = int(np.argmax(logits[-1]))
            decoded.append(nxt)
            if nxt == eos_id:
                break
            tgt_in.append(nxt)

        return decoded, last_A


# =============================================================================
# 3. Text Generation Sampling Strategies (Section 12.3.2)
# =============================================================================

class TextGenerationSampler:
    """Text generation sampling strategies (Section 12.3.2):
    Greedy, Temperature scaling (Eq 12.35), Top-k, Top-p (nucleus), Beam search (Eq 12.34).
    """

    @staticmethod
    def greedy_search(logits: np.ndarray) -> int:
        """Select token with highest probability."""
        return int(np.argmax(logits))

    @staticmethod
    def sample_temperature(
        logits: np.ndarray,
        temperature: float = 1.0,
        seed: int | np.random.Generator | None = None,
    ) -> int:
        """Temperature-scaled sampling (Eq 12.35): p_i = exp(z_i / T) / sum_j exp(z_j / T)."""
        if temperature <= 1e-4:
            return TextGenerationSampler.greedy_search(logits)
        scaled_logits = np.asarray(logits, dtype=np.float64) / temperature
        probs = softmax(scaled_logits, axis=-1)
        rng = _resolve_rng(seed)
        return int(rng.choice(len(probs), p=probs))

    @staticmethod
    def sample_top_k(
        logits: np.ndarray,
        k: int,
        temperature: float = 1.0,
        seed: int | np.random.Generator | None = None,
    ) -> int:
        """Top-k sampling: keep only top k tokens, renormalize, and sample."""
        logits = np.asarray(logits, dtype=np.float64)
        k = max(1, min(int(k), len(logits)))
        if k == 1 or temperature <= 1e-4:
            return TextGenerationSampler.greedy_search(logits)
        top_k_indices = np.argpartition(logits, -k)[-k:]
        top_k_logits = logits[top_k_indices] / max(temperature, 1e-4)
        top_k_probs = softmax(top_k_logits, axis=-1)

        rng = _resolve_rng(seed)
        return int(rng.choice(top_k_indices, p=top_k_probs))

    @staticmethod
    def sample_top_p(
        logits: np.ndarray,
        p: float = 0.9,
        temperature: float = 1.0,
        seed: int | np.random.Generator | None = None,
    ) -> int:
        """Top-p (nucleus) sampling: keep smallest set with cumulative prob >= p."""
        logits = np.asarray(logits, dtype=np.float64)
        if p <= 0.0 or temperature <= 1e-4:
            return TextGenerationSampler.greedy_search(logits)

        scaled_logits = logits / max(temperature, 1e-4)
        probs = softmax(scaled_logits, axis=-1)
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]

        if p >= 1.0:
            valid_indices = sorted_indices
        else:
            cumulative_probs = np.cumsum(sorted_probs)
            cutoff = min(int(np.searchsorted(cumulative_probs, p)), len(sorted_indices) - 1)
            valid_indices = sorted_indices[: cutoff + 1]

        valid_probs = probs[valid_indices]
        valid_probs = valid_probs / np.sum(valid_probs)

        rng = _resolve_rng(seed)
        return int(rng.choice(valid_indices, p=valid_probs))

    @staticmethod
    def beam_search(
        step_fn: Callable[[list[int]], np.ndarray],
        start_tokens: list[int],
        beam_width: int = 3,
        max_steps: int = 5,
        eos_token_id: int | None = None,
        length_penalty: float = 0.0,
    ) -> list[tuple[list[int], float]]:
        """Beam search (Section 12.3.2, Eq 12.34) with optional EOS freezing & length penalty."""
        # Each beam: (sequence, raw_cumulative_log_prob, finished)
        beams: list[tuple[list[int], float, bool]] = [(list(start_tokens), 0.0, False)]

        def score_beam(seq: list[int], raw_lp: float) -> float:
            if length_penalty <= 0.0:
                return raw_lp
            return raw_lp / (max(1, len(seq)) ** length_penalty)

        for _ in range(max_steps):
            if all(fin for _, _, fin in beams):
                break
            candidates: list[tuple[list[int], float, bool]] = []
            for seq, cum_log_prob, finished in beams:
                if finished:
                    candidates.append((seq, cum_log_prob, True))
                    continue
                logits = step_fn(seq)
                lp = log_softmax(np.asarray(logits, dtype=np.float64), axis=-1)
                k = min(beam_width, len(lp))
                top_tokens = np.argpartition(lp, -k)[-k:]
                for tok in top_tokens:
                    tok_i = int(tok)
                    is_eos = eos_token_id is not None and tok_i == eos_token_id
                    candidates.append((seq + [tok_i], cum_log_prob + float(lp[tok_i]), is_eos))

            candidates.sort(key=lambda b: score_beam(b[0], b[1]), reverse=True)
            beams = candidates[:beam_width]

        return [(seq, score_beam(seq, lp)) for seq, lp, _ in beams]


# =============================================================================
# 4. Low-Rank Adaptation (LoRA, Section 12.3.5)
# =============================================================================

class LoRALinear:
    """Low-Rank Adaptation (LoRA) layer (Section 12.3.5, Eq 12.36, Figure 12.21).

    Y = X W_0 + (alpha / R) * X A B, where W_0 is frozen, A in R^{D_in x R}, B in R^{R x D_out}.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        rng = np.random.default_rng(seed)
        self.W_0 = rng.normal(0.0, 0.05, size=(in_features, out_features))
        self.A = rng.normal(0.0, 0.05, size=(in_features, rank))
        self.B = np.zeros((rank, out_features), dtype=np.float64)

        self._mA = np.zeros_like(self.A)
        self._vA = np.zeros_like(self.A)
        self._mB = np.zeros_like(self.B)
        self._vB = np.zeros_like(self.B)
        self._step = 0

    def forward_with_cache(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward pass returning output and cache for analytical LoRA backprop."""
        base_out = X @ self.W_0
        XA = X @ self.A
        lora_out = (XA @ self.B) * self.scaling
        return base_out + lora_out, {"X": X, "XA": XA}

    def forward(self, X: np.ndarray) -> np.ndarray:
        out, _ = self.forward_with_cache(X)
        return out

    def backward(
        self,
        grad_out: np.ndarray,
        cache: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute analytical gradients (dX, dA, dB); W_0 remains frozen."""
        X = cache["X"]
        XA = cache["XA"]
        dB = self.scaling * (XA.T @ grad_out)
        dA = self.scaling * (X.T @ (grad_out @ self.B.T))
        dX = grad_out @ self.W_0.T + self.scaling * ((grad_out @ self.B.T) @ self.A.T)
        return dX, dA, dB

    def update_adam(
        self,
        dA: np.ndarray,
        dB: np.ndarray,
        lr: float = 2e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Update trainable low-rank factors (A, B) with Adam; W_0 is never touched."""
        self._step += 1
        for param, grad, m, v in [
            (self.A, dA, self._mA, self._vA),
            (self.B, dB, self._mB, self._vB),
        ]:
            m[:] = beta1 * m + (1.0 - beta1) * grad
            v[:] = beta2 * v + (1.0 - beta2) * (grad ** 2)
            m_hat = m / (1.0 - beta1 ** self._step)
            v_hat = v / (1.0 - beta2 ** self._step)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit_adapter(
        self,
        X: np.ndarray,
        Y_target: np.ndarray,
        epochs: int = 80,
        lr: float = 2e-2,
    ) -> list[float]:
        """Train LoRA adapters (A, B) to minimize MSE against Y_target with W_0 frozen."""
        N = X.shape[0]
        losses: list[float] = []
        for _ in range(epochs):
            pred, cache = self.forward_with_cache(X)
            diff = pred - Y_target
            loss = float(np.mean(diff ** 2))
            grad_out = (2.0 / (N * self.out_features)) * diff
            _, dA, dB = self.backward(grad_out, cache)
            self.update_adam(dA, dB, lr=lr)
            losses.append(loss)
        return losses

    def merge_weights(self) -> np.ndarray:
        """Eq 12.36: W_hat = W_0 + (alpha / R) * A @ B."""
        return self.W_0 + self.scaling * (self.A @ self.B)


# =============================================================================
# 5. Modern LLM Primitives: RoPE & Grouped-Query Attention (GQA)
# =============================================================================

class RotaryPositionalEmbedding:
    """Rotary Position Embedding (RoPE, Su et al. 2021).

    Rotates pairs (2i, 2i+1) so inner products depend strictly on relative offset (m - n):
    <RoPE(q, m), RoPE(k, n)> = <RoPE(q, m - n), k>.
    """

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        if dim % 2 != 0:
            raise ValueError("RoPE dimension must be even.")
        self.dim = dim
        self.base = base
        half = dim // 2
        self.inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        assert len(self.inv_freq) == half

    def apply(
        self,
        x: np.ndarray,
        positions: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply rotary position embeddings to x of shape (..., seq_len, dim) or (seq_len, dim)."""
        seq_len = x.shape[-2]
        if positions is None:
            pos = np.arange(seq_len, dtype=np.float64)
        else:
            pos = np.asarray(positions, dtype=np.float64)

        angles = pos[..., :, None] * self.inv_freq[None, :]  # (..., seq_len, dim/2)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        out = np.empty_like(x, dtype=np.float64)
        out[..., 0::2] = x_even * cos_a - x_odd * sin_a
        out[..., 1::2] = x_even * sin_a + x_odd * cos_a
        return out


class GroupedQueryAttention:
    """Grouped-Query Attention (GQA, Ainslie et al. 2023) & Multi-Query Attention (MQA).

    Reduces KV-cache memory by sharing `num_kv_heads` K/V projections across `num_q_heads` Q heads.
    When `num_kv_heads == num_q_heads`, reduces identically to standard MHA.
    When `num_kv_heads == 1`, reduces to Multi-Query Attention (MQA).
    """

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        seed: int | None = None,
    ) -> None:
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads.")
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_q_heads // num_kv_heads
        self.d_k = d_model // num_q_heads
        self.d_v = d_model // num_q_heads

        rng = np.random.default_rng(seed)
        self.W_Q = rng.normal(0.0, 0.02, size=(num_q_heads, d_model, self.d_k))
        self.W_K = rng.normal(0.0, 0.02, size=(num_kv_heads, d_model, self.d_k))
        self.W_V = rng.normal(0.0, 0.02, size=(num_kv_heads, d_model, self.d_v))
        self.W_O = rng.normal(0.0, 0.02, size=(num_q_heads * self.d_v, d_model))
        self.attention = ScaledDotProductAttention(self.d_k)

    def kv_cache_ratio(self) -> float:
        """Fraction of KV-cache memory relative to full Multi-Head Attention."""
        return self.num_kv_heads / float(self.num_q_heads)

    def forward(
        self,
        X: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        head_outputs = []
        head_attentions = []

        K_kv = [X @ self.W_K[g] for g in range(self.num_kv_heads)]
        V_kv = [X @ self.W_V[g] for g in range(self.num_kv_heads)]

        for h in range(self.num_q_heads):
            kv_idx = h // self.group_size
            Q_h = X @ self.W_Q[h]
            H_h, A_h = self.attention.forward(Q_h, K_kv[kv_idx], V_kv[kv_idx], mask=mask)
            head_outputs.append(H_h)
            head_attentions.append(A_h)

        H_concat = np.concatenate(head_outputs, axis=-1)
        Y = H_concat @ self.W_O
        return Y, np.stack(head_attentions, axis=0)


# =============================================================================
# 6. Synthetic Language & Seq2Seq Datasets + Simulation-Driven Figures
# =============================================================================

def _make_structured_lm_corpus() -> tuple[list[list[int]], list[str]]:
    """Small structured token vocabulary (V=12) for fast GPT & MLM training."""
    vocab = ["<mask>", "<bos>", "<eos>", "the", "cat", "dog", "sat", "ran", "on", "mat", "rug", "park"]
    # Grammar patterns: <bos> the {cat|dog} {sat|ran} on the {mat|rug|park} <eos>
    patterns = [
        [1, 3, 4, 6, 8, 3, 9, 2],
        [1, 3, 4, 7, 8, 3, 10, 2],
        [1, 3, 5, 6, 8, 3, 10, 2],
        [1, 3, 5, 7, 8, 3, 11, 2],
        [1, 3, 4, 6, 8, 3, 11, 2],
        [1, 3, 5, 7, 8, 3, 9, 2],
    ]
    return patterns, vocab


def _train_demo_gpt() -> tuple[GPTDecoderModel, list[float], list[str]]:
    seqs, vocab = _make_structured_lm_corpus()
    gpt = GPTDecoderModel(vocab_size=len(vocab), d_model=24, num_heads=2, num_layers=1, seed=42)
    losses = gpt.fit(seqs, epochs=55, lr=2.5e-2, seed=42)
    return gpt, losses, vocab


def _draw_arch_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    color: str = "#2c3e50",
    bgcolor: str = "#f8f9fa",
    fontsize: float = 8.8,
) -> None:
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.12",
        linewidth=1.5,
        edgecolor=color,
        facecolor=bgcolor,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color)


def generate_figure_12_15(
    save_dir: str | None = None,
    gpt_model: GPTDecoderModel | None = None,
    losses: list[float] | None = None,
) -> plt.Figure:
    """Figure 12.15: GPT Decoder Architecture + Real Training Loss & Next-Token Probabilities."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    vocab = _make_structured_lm_corpus()[1]
    if gpt_model is None or losses is None:
        gpt_model, losses, vocab = _train_demo_gpt()

    fig, (ax_arch, ax_plot) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.15: GPT Decoder Transformer Architecture & Trained Prediction", fontsize=12.5, fontweight="bold")

    # Left: Architecture diagram
    ax_arch.set_xlim(-0.2, 6.2)
    ax_arch.set_ylim(-0.2, 7.8)
    ax_arch.axis("off")
    ax_arch.set_title("(a) Autoregressive Decoder Stack", fontsize=10.5, pad=6)

    _draw_arch_box(ax_arch, 1.1, 0.2, 3.8, 0.55, "Input Tokens $\\{x_1, \\dots, x_N\\}$", "#2c3e50", "#eaecee")
    _draw_arch_box(ax_arch, 1.1, 1.3, 3.8, 0.65, "Token Embedding + Sinusoidal PE", "#2980b9", "#ebf5fb")
    ax_arch.annotate("", xy=(3.0, 1.3), xytext=(3.0, 0.75), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))

    _draw_arch_box(ax_arch, 0.9, 2.5, 4.2, 0.65, "Causal Masked Self-Attention Layer 1", "#8e44ad", "#f4ecf7")
    _draw_arch_box(ax_arch, 0.9, 3.65, 4.2, 0.65, "Causal Masked Self-Attention Layer $L$", "#8e44ad", "#f4ecf7")
    ax_arch.annotate("", xy=(3.0, 2.5), xytext=(3.0, 1.95), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))
    ax_arch.annotate("", xy=(3.0, 3.65), xytext=(3.0, 3.15), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))

    _draw_arch_box(ax_arch, 1.1, 4.85, 3.8, 0.6, "Linear-Softmax Head (LSM)", "#27ae60", "#eafaf1")
    ax_arch.annotate("", xy=(3.0, 4.85), xytext=(3.0, 4.3), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))

    _draw_arch_box(ax_arch, 1.1, 6.05, 3.8, 0.6, "Next-Token Prob. $p(x_{n+1} \\mid x_{1:n})$", "#c0392b", "#fadbd8")
    ax_arch.annotate("", xy=(3.0, 6.05), xytext=(3.0, 5.45), arrowprops=dict(arrowstyle="->", lw=1.5, color="#c0392b"))
    ax_arch.text(3.0, 7.1, "KV Cache reuses past $(K_{\\leq t}, V_{\\leq t})$: $O(N^2 D) \\to O(ND)$",
                 ha="center", va="center", fontsize=8.8, color="#2c3e50", style="italic")

    # Right: Real training loss + next-token probs for prompt [<bos>, the, cat, sat, on, the]
    ax_plot.plot(losses, color="#2980b9", lw=2.2, label="Teacher-Forcing CE Loss")
    ax_plot.set_title("(b) Trained GPT Loss & Next-Token Distribution", fontsize=10.5, pad=6)
    ax_plot.set_xlabel("Training Epoch", fontsize=9.5)
    ax_plot.set_ylabel("Cross-Entropy Loss", fontsize=9.5, color="#2980b9")
    ax_plot.grid(True, alpha=0.3, ls="--")

    # Inset bar chart of top predicted tokens after "<bos> the cat sat on the"
    prompt = [1, 3, 4, 6, 8, 3]
    logits, _ = gpt_model.forward(prompt)
    probs = softmax(logits[-1], axis=-1)
    top_idx = np.argsort(probs)[::-1][:5]
    ax_in = ax_plot.inset_axes([0.42, 0.40, 0.54, 0.52])
    ax_in.barh(np.arange(5)[::-1], probs[top_idx], color="#27ae60", alpha=0.85)
    ax_in.set_yticks(np.arange(5)[::-1])
    ax_in.set_yticklabels([vocab[i] for i in top_idx], fontsize=8)
    ax_in.set_xlim(0.0, 1.0)
    ax_in.set_title("Next after '...on the'", fontsize=8.5, pad=3)
    ax_in.tick_params(axis="x", labelsize=7.5)
    ax_in.grid(axis="x", alpha=0.3, ls="--")

    _save_figure(fig, "Figure_12_15", save_dir)
    return fig


def generate_figure_12_16(
    save_dir: str | None = None,
    gpt_model: GPTDecoderModel | None = None,
) -> plt.Figure:
    """Figure 12.16: Causal Attention Mask Matrix & Real Learned Causal Attention Weights."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    vocab = _make_structured_lm_corpus()[1]
    if gpt_model is None:
        gpt_model, _, vocab = _train_demo_gpt()

    seq = [1, 3, 4, 6, 8, 3, 9]
    toks = [vocab[i] for i in seq]
    N = len(toks)
    _, attentions = gpt_model.forward(seq)
    A_h0 = attentions[0][0]  # layer 0, head 0: (N, N)

    fig, (ax_m, ax_a) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.16: Causal Mask Structure & Learned Causal Attention Weights", fontsize=12.5, fontweight="bold")

    # Left: Binary mask structure
    mask_mat = np.tril(np.ones((N, N)))
    ax_m.imshow(np.where(mask_mat == 1, 0.75, 0.15), cmap="coolwarm", vmin=0.0, vmax=1.0)
    ax_m.set_xticks(range(N))
    ax_m.set_yticks(range(N))
    ax_m.set_xticklabels(toks, fontsize=9, rotation=35, ha="right")
    ax_m.set_yticklabels(toks, fontsize=9)
    for i in range(N):
        for j in range(N):
            if j <= i:
                ax_m.text(j, i, "0", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
            else:
                ax_m.text(j, i, r"$-\infty$", ha="center", va="center", fontsize=8.5, color="#78281f", fontweight="bold")
    ax_m.set_title("(a) Additive Causal Mask $M_{ij}$", fontsize=10.5, pad=6)
    ax_m.set_xlabel("Keys ($j$)", fontsize=9.5)
    ax_m.set_ylabel("Queries ($i$)", fontsize=9.5)

    # Right: Real softmax attention matrix (upper triangle exact 0.0)
    im = ax_a.imshow(A_h0, cmap="YlGnBu", vmin=0.0, vmax=max(0.5, float(np.max(A_h0))))
    ax_a.set_xticks(range(N))
    ax_a.set_yticks(range(N))
    ax_a.set_xticklabels(toks, fontsize=9, rotation=35, ha="right")
    ax_a.set_yticklabels(toks, fontsize=9)
    for i in range(N):
        for j in range(N):
            val = A_h0[i, j]
            txt_col = "white" if val > 0.35 else ("#b2bec3" if j > i else "#2d3436")
            ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.8, color=txt_col)
    fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04, label="Attention Weight $A_{ij}$")
    ax_a.set_title("(b) Real Trained Decoder Attention (Head 0)", fontsize=10.5, pad=6)
    ax_a.set_xlabel("Keys ($j$)", fontsize=9.5)
    ax_a.set_ylabel("Queries ($i$)", fontsize=9.5)

    _save_figure(fig, "Figure_12_16", save_dir)
    return fig


def generate_figure_12_17(
    save_dir: str | None = None,
    gpt_model: GPTDecoderModel | None = None,
) -> plt.Figure:
    """Figure 12.17: Real GPT Conditional Probability Profiles Across Decoding Strategies."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    if gpt_model is None:
        gpt_model, _, _ = _train_demo_gpt()

    prompt = [1, 3]  # <bos> the
    n_gen = 16

    # Real model rollout for Greedy/Beam vs Temperature (T=1.2) vs Top-p (p=0.85)
    def step_fn(seq_so_far: list[int]) -> np.ndarray:
        lg, _ = gpt_model.forward(seq_so_far[-gpt_model.max_seq_len :])
        return lg[-1]

    beams = TextGenerationSampler.beam_search(step_fn, prompt, beam_width=3, max_steps=n_gen)
    beam_seq = beams[0][0]
    beam_probs = []
    for k in range(len(prompt), len(beam_seq)):
        p_vec = softmax(step_fn(beam_seq[:k]), axis=-1)
        beam_probs.append(float(p_vec[beam_seq[k]]))

    _, temp_probs = gpt_model.generate(prompt, max_new_tokens=n_gen, strategy="temperature", temperature=1.3, seed=17)
    _, topp_probs = gpt_model.generate(prompt, max_new_tokens=n_gen, strategy="top_p", temperature=1.0, top_p=0.85, seed=29)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.17: Trained GPT Decoding Strategies — Step Probabilities & Temperature Entropy", fontsize=12.2, fontweight="bold")

    steps = np.arange(1, n_gen + 1)
    ax_l.plot(steps, beam_probs, "-o", color="#2980b9", lw=2.0, ms=4.5, label="Beam Search (B=3)")
    ax_l.plot(steps, topp_probs, "-^", color="#27ae60", lw=1.8, ms=4.5, label="Top-$p$ Sampling (p=0.85)")
    ax_l.plot(steps, temp_probs, "-s", color="#c0392b", lw=1.8, ms=4.5, label="Temperature Sampling (T=1.3)")
    ax_l.set_ylim(0.0, 1.05)
    ax_l.set_xlabel("Generated Token Step $n$", fontsize=9.5)
    ax_l.set_ylabel(r"Conditional Probability $p(x_n \mid x_{<n})$", fontsize=9.5)
    ax_l.set_title("(a) Real Step-by-Step Generation Probabilities", fontsize=10.5, pad=6)
    ax_l.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax_l.grid(True, alpha=0.3, ls="--")

    # Right: Temperature sweep vs Shannon Entropy and Top-p Nucleus size on real model logits
    logits_ctx = step_fn([1, 3, 4])  # after "<bos> the cat"
    temps = np.linspace(0.2, 2.5, 25)
    entropies = []
    nucleus_sizes = []
    for T in temps:
        p_t = softmax(logits_ctx / T, axis=-1)
        ent = -float(np.sum(p_t * np.log(p_t + 1e-12)))
        entropies.append(ent)
        s_p = np.sort(p_t)[::-1]
        nuc = int(np.searchsorted(np.cumsum(s_p), 0.90)) + 1
        nucleus_sizes.append(nuc)

    ax_r.plot(temps, entropies, color="#8e44ad", lw=2.2, label="Shannon Entropy $H(p)$ (nats)")
    ax_r.axvline(1.0, color="#636e72", ls=":", lw=1.2, label="Standard T=1.0")
    ax_r.set_xlabel("Temperature $T$", fontsize=9.5)
    ax_r.set_ylabel("Entropy (nats)", fontsize=9.5, color="#8e44ad")
    ax_r.set_title("(b) Temperature Effect on Entropy & Top-0.9 Nucleus Size", fontsize=10.5, pad=6)
    ax_r.grid(True, alpha=0.3, ls="--")

    ax_r2 = ax_r.twinx()
    ax_r2.plot(temps, nucleus_sizes, "--o", color="#e67e22", lw=1.8, ms=3.5, label="Top-0.9 Nucleus |V_p|")
    ax_r2.set_ylabel("Nucleus Vocabulary Count", fontsize=9.5, color="#e67e22")
    ax_r2.set_ylim(0, gpt_model.vocab_size + 1)

    lines1, labels1 = ax_r.get_legend_handles_labels()
    lines2, labels2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left", frameon=True)

    _save_figure(fig, "Figure_12_17", save_dir)
    return fig


def generate_figure_12_18(
    save_dir: str | None = None,
    mlm_model: MaskedLanguageModel | None = None,
) -> plt.Figure:
    """Figure 12.18: Bidirectional Encoder (BERT) Architecture + Real MLM Mask Restoration."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    seqs, vocab = _make_structured_lm_corpus()
    if mlm_model is None:
        mlm_model = MaskedLanguageModel(vocab_size=len(vocab), d_model=24, num_heads=2, mask_token_id=0, seed=42)
        mlm_model.fit(seqs, epochs=75, lr=2.5e-2, seed=42)

    # Query: "<bos> the <mask> sat on the mat <eos>" -> ground truth "cat" (id=4)
    masked_query = [1, 3, 0, 6, 8, 3, 9, 2]
    logits, A_bidir = mlm_model.forward(masked_query)
    probs_mask = softmax(logits[2], axis=-1)
    top5 = np.argsort(probs_mask)[::-1][:5]

    fig, (ax_arch, ax_res, ax_bar) = plt.subplots(
        1, 3, figsize=(15.2, 4.9), dpi=300, layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1.15, 0.9]},
    )
    fig.suptitle("Figure 12.18: Bidirectional Encoder (BERT) & Trained MLM Mask Prediction", fontsize=12.5, fontweight="bold")

    ax_arch.set_xlim(-0.2, 6.2)
    ax_arch.set_ylim(-0.2, 7.6)
    ax_arch.axis("off")
    ax_arch.set_title("(a) Bidirectional Encoder Architecture", fontsize=10.5, pad=6)

    _draw_arch_box(ax_arch, 0.4, 0.2, 5.2, 0.55, r"Masked Input $\{x_1, \langle\mathrm{mask}\rangle, \dots, x_N\}$", "#2c3e50", "#eaecee", 8.2)
    _draw_arch_box(ax_arch, 0.4, 1.3, 5.2, 0.6, "Token + Position Embedding", "#2980b9", "#ebf5fb", 8.5)
    ax_arch.annotate("", xy=(3.0, 1.3), xytext=(3.0, 0.75), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))
    _draw_arch_box(ax_arch, 0.4, 2.45, 5.2, 0.7, "Bidirectional Self-Attention Layer 1", "#8e44ad", "#f4ecf7", 8.3)
    _draw_arch_box(ax_arch, 0.4, 3.65, 5.2, 0.7, "Bidirectional Self-Attention Layer $L$", "#8e44ad", "#f4ecf7", 8.3)
    ax_arch.annotate("", xy=(3.0, 2.45), xytext=(3.0, 1.9), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))
    ax_arch.annotate("", xy=(3.0, 3.65), xytext=(3.0, 3.15), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))
    _draw_arch_box(ax_arch, 0.4, 4.9, 5.2, 0.6, "Shared MLM Linear-Softmax Heads", "#27ae60", "#eafaf1", 8.3)
    ax_arch.annotate("", xy=(3.0, 4.9), xytext=(3.0, 4.35), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))
    _draw_arch_box(ax_arch, 0.4, 6.1, 5.2, 0.6, r"Reconstructed Masked Tokens $\hat{x}_i$", "#c0392b", "#fadbd8", 8.3)
    ax_arch.annotate("", xy=(3.0, 6.1), xytext=(3.0, 5.5), arrowprops=dict(arrowstyle="->", lw=1.5, color="#c0392b"))
    ax_arch.text(3.0, 7.1, "15% Masked: 80% [MASK] / 10% Rand / 10% Same", ha="center", fontsize=8.3, style="italic", color="#2c3e50")

    # Middle: Bidirectional attention heatmap
    toks_q = [vocab[i] for i in masked_query]
    im = ax_res.imshow(A_bidir[0], cmap="PuBu", vmin=0.0, vmax=max(0.5, float(np.max(A_bidir[0]))))
    ax_res.set_xticks(range(len(toks_q)))
    ax_res.set_yticks(range(len(toks_q)))
    ax_res.set_xticklabels(toks_q, fontsize=8.5, rotation=35, ha="right")
    ax_res.set_yticklabels(toks_q, fontsize=8.5)
    ax_res.axhline(2, color="#d63031", lw=1.3, ls="--", alpha=0.8)
    ax_res.set_title("(b) Learned Bidirectional Attention", fontsize=10.5, pad=6)
    fig.colorbar(im, ax=ax_res, fraction=0.046, pad=0.04, label="Attention Weight")

    # Right: Top-5 predictions at <mask> position
    colors_bar = ["#00b894" if vocab[i] in ("cat", "dog") else "#636e72" for i in top5]
    y_pos = np.arange(5)[::-1]
    ax_bar.barh(y_pos, probs_mask[top5], color=colors_bar, alpha=0.9)
    for y_p, p_val in zip(y_pos, probs_mask[top5]):
        ax_bar.text(min(p_val + 0.02, 0.88), y_p, f"{p_val:.2f}", va="center", fontsize=8.5, color="#2d3436")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([vocab[i] for i in top5], fontsize=9.5)
    ax_bar.set_xlim(0.0, 1.02)
    ax_bar.set_xlabel("Predicted Probability", fontsize=9.5)
    ax_bar.set_title("(c) Top-5 Predictions at <mask>", fontsize=10.5, pad=6)
    ax_bar.grid(axis="x", alpha=0.3, ls="--")

    _save_figure(fig, "Figure_12_18", save_dir)
    return fig


def _train_demo_seq2seq() -> tuple[Seq2SeqTransformer, list[float], list[float]]:
    """Train a compact Seq2SeqTransformer on a 4-token sequence reversal task."""
    # Vocab: 0=<pad>, 1=<bos>, 2=<eos>, 3..8 = tokens A..F
    rng = np.random.default_rng(42)
    src_seqs, tgt_ins, tgt_outs = [], [], []
    for _ in range(18):
        core = rng.choice(np.arange(3, 9), size=4, replace=False).tolist()
        rev = core[::-1]
        src_seqs.append(core)
        tgt_ins.append([1] + rev)
        tgt_outs.append(rev + [2])

    s2s = Seq2SeqTransformer(vocab_size=9, d_model=24, num_heads=2, max_seq_len=16, seed=42)
    losses, accs = s2s.fit(src_seqs, tgt_ins, tgt_outs, epochs=75, lr=2.5e-2, seed=42)
    return s2s, losses, accs


def generate_figure_12_19(
    save_dir: str | None = None,
    seq2seq_model: Seq2SeqTransformer | None = None,
) -> plt.Figure:
    """Figure 12.19: Cross-Attention Mechanism & Learned Sequence-Reversal Alignment."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    if seq2seq_model is None:
        seq2seq_model, _, _ = _train_demo_seq2seq()

    src_sample = [3, 5, 7, 8]
    tgt_in_sample = [1, 8, 7, 5, 3]
    _, A_cross = seq2seq_model.forward(src_sample, tgt_in_sample)
    # Average across heads for clean alignment visualization (4 target tokens x 4 source tokens)
    A_mean = np.mean(A_cross, axis=0)[:4, :]

    fig, (ax_diag, ax_align) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.19: Cross-Attention Architecture & Learned Reversal Alignment", fontsize=12.5, fontweight="bold")

    ax_diag.set_xlim(-0.2, 7.0)
    ax_diag.set_ylim(-0.2, 6.2)
    ax_diag.axis("off")
    ax_diag.set_title("(a) Cross-Attention Flow", fontsize=10.5, pad=6)

    _draw_arch_box(ax_diag, 0.5, 0.3, 2.0, 0.55, "Decoder $Y_{\\mathrm{dec}}$", "#2980b9", "#ebf5fb")
    _draw_arch_box(ax_diag, 3.8, 0.3, 2.2, 0.55, "Encoder $Z_{\\mathrm{enc}}$", "#27ae60", "#eafaf1")
    _draw_arch_box(ax_diag, 0.9, 1.45, 1.2, 0.5, "$W_Q$", "#2980b9", "#ebf5fb")
    _draw_arch_box(ax_diag, 3.2, 1.45, 1.2, 0.5, "$W_K$", "#27ae60", "#eafaf1")
    _draw_arch_box(ax_diag, 4.9, 1.45, 1.2, 0.5, "$W_V$", "#e67e22", "#fef5e7")
    ax_diag.annotate("", xy=(1.5, 1.45), xytext=(1.5, 0.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.annotate("", xy=(3.8, 1.45), xytext=(4.6, 0.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.annotate("", xy=(5.5, 1.45), xytext=(5.1, 0.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))

    _draw_arch_box(ax_diag, 1.4, 2.6, 3.0, 0.55, r"$\mathrm{Softmax}(Q K^T / \sqrt{D_k})$", "#8e44ad", "#f4ecf7")
    ax_diag.annotate("", xy=(2.2, 2.6), xytext=(1.5, 1.95), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.annotate("", xy=(3.6, 2.6), xytext=(3.8, 1.95), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))

    _draw_arch_box(ax_diag, 2.2, 3.8, 2.4, 0.55, "MatMul ($A \\cdot V$)", "#c0392b", "#fadbd8")
    ax_diag.annotate("", xy=(3.0, 3.8), xytext=(2.9, 3.15), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.plot([5.5, 5.5, 4.6], [1.95, 4.07, 4.07], lw=1.3, color="#2c3e50")
    ax_diag.annotate("", xy=(4.6, 4.07), xytext=(4.8, 4.07), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))

    _draw_arch_box(ax_diag, 2.2, 5.0, 2.4, 0.55, "Cross-Attention Output", "#2c3e50", "#eaecee")
    ax_diag.annotate("", xy=(3.4, 5.0), xytext=(3.4, 4.35), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"))

    # Right: Real alignment matrix
    labels_map = {1: "<bos>", 3: "A", 5: "C", 7: "E", 8: "F"}
    src_lbls = [labels_map[t] for t in src_sample]
    tgt_lbls = [labels_map[t] for t in tgt_in_sample[:4]]
    im = ax_align.imshow(A_mean, cmap="OrRd", vmin=0.0, vmax=max(0.5, float(np.max(A_mean))))
    ax_align.set_xticks(range(4))
    ax_align.set_yticks(range(4))
    ax_align.set_xticklabels(src_lbls, fontsize=9.5)
    ax_align.set_yticklabels(tgt_lbls, fontsize=9.5)
    for i in range(4):
        for j in range(4):
            val = A_mean[i, j]
            ax_align.text(j, i, f"{val:.2f}", ha="center", va="center",
                          fontsize=9, color="white" if val > 0.35 else "#2d3436", fontweight="bold")
    fig.colorbar(im, ax=ax_align, fraction=0.046, pad=0.04, label="Mean Cross-Attention")
    ax_align.set_title("(b) Learned Cross-Attention Alignment (Reversal Task)", fontsize=10.5, pad=6)
    ax_align.set_xlabel("Encoder Source Keys ($Z_{\\mathrm{enc}}$)", fontsize=9.5)
    ax_align.set_ylabel("Decoder Target Queries ($Y_{\\mathrm{dec}}$)", fontsize=9.5)

    _save_figure(fig, "Figure_12_19", save_dir)
    return fig


def generate_figure_12_20(
    save_dir: str | None = None,
    seq2seq_model: Seq2SeqTransformer | None = None,
    losses: list[float] | None = None,
    accs: list[float] | None = None,
) -> plt.Figure:
    """Figure 12.20: Full Sequence-to-Sequence Transformer & Training Learning Curves."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False
    if seq2seq_model is None or losses is None or accs is None:
        seq2seq_model, losses, accs = _train_demo_seq2seq()

    fig, (ax_arch, ax_curve) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.20: Sequence-to-Sequence Transformer & Reversal Training Curve", fontsize=12.5, fontweight="bold")

    ax_arch.set_xlim(-0.3, 9.2)
    ax_arch.set_ylim(-0.2, 7.6)
    ax_arch.axis("off")
    ax_arch.set_title("(a) Encoder–Decoder Architecture", fontsize=10.5, pad=6)

    ax_arch.text(1.9, 7.0, "Encoder", ha="center", fontsize=11, fontweight="bold", color="#2980b9")
    ax_arch.text(6.8, 7.0, "Decoder", ha="center", fontsize=11, fontweight="bold", color="#e67e22")

    _draw_arch_box(ax_arch, 0.3, 0.3, 3.2, 0.55, "Source Tokens $X$", "#2c3e50", "#eaecee", 8.5)
    _draw_arch_box(ax_arch, 0.3, 1.3, 3.2, 0.55, "Embed + PE", "#2980b9", "#ebf5fb", 8.5)
    _draw_arch_box(ax_arch, 0.3, 2.35, 3.2, 0.85, "Bidirectional\nSelf-Attention Stack", "#2980b9", "#ebf5fb", 8.5)
    _draw_arch_box(ax_arch, 0.3, 3.8, 3.2, 0.6, "Encoder Latent $Z$", "#27ae60", "#eafaf1", 8.5)
    ax_arch.annotate("", xy=(1.9, 1.3), xytext=(1.9, 0.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_arch.annotate("", xy=(1.9, 2.35), xytext=(1.9, 1.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_arch.annotate("", xy=(1.9, 3.8), xytext=(1.9, 3.2), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))

    _draw_arch_box(ax_arch, 5.0, 0.3, 3.6, 0.55, r"Shifted Targets $\langle\mathrm{bos}\rangle, Y_{1:N-1}$", "#2c3e50", "#eaecee", 8.5)
    _draw_arch_box(ax_arch, 5.0, 1.3, 3.6, 0.55, "Embed + PE", "#e67e22", "#fef5e7", 8.5)
    _draw_arch_box(ax_arch, 5.0, 2.35, 3.6, 0.85, "Causal Self-Attn +\nCross-Attention Stack", "#e67e22", "#fef5e7", 8.5)
    _draw_arch_box(ax_arch, 5.0, 3.8, 3.6, 0.6, "Linear-Softmax (LSM)", "#8e44ad", "#f4ecf7", 8.5)
    _draw_arch_box(ax_arch, 5.0, 5.0, 3.6, 0.6, "Predicted Sequence $\\hat{Y}$", "#c0392b", "#fadbd8", 8.5)
    ax_arch.annotate("", xy=(6.8, 1.3), xytext=(6.8, 0.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_arch.annotate("", xy=(6.8, 2.35), xytext=(6.8, 1.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_arch.annotate("", xy=(6.8, 3.8), xytext=(6.8, 3.2), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_arch.annotate("", xy=(6.8, 5.0), xytext=(6.8, 4.4), arrowprops=dict(arrowstyle="->", lw=1.4, color="#c0392b"))

    ax_arch.plot([3.5, 4.3, 4.3], [4.1, 4.1, 2.77], lw=1.5, color="#27ae60")
    ax_arch.annotate("", xy=(5.0, 2.77), xytext=(4.3, 2.77), arrowprops=dict(arrowstyle="->", lw=1.5, color="#27ae60"))
    ax_arch.text(4.25, 4.4, "$K, V$", ha="center", fontsize=8.5, fontweight="bold", color="#27ae60")

    # Right: Real Seq2Seq training curves
    ep = np.arange(1, len(losses) + 1)
    ax_curve.plot(ep, losses, color="#c0392b", lw=2.2, label="Cross-Entropy Loss")
    ax_curve.set_xlabel("Training Epoch", fontsize=9.5)
    ax_curve.set_ylabel("Cross-Entropy Loss", fontsize=9.5, color="#c0392b")
    ax_curve.set_title("(b) Seq2Seq Learning Dynamics (Sequence Reversal)", fontsize=10.5, pad=6)
    ax_curve.grid(True, alpha=0.3, ls="--")

    ax_acc = ax_curve.twinx()
    ax_acc.plot(ep, np.array(accs) * 100.0, color="#0984e3", lw=2.2, ls="--", label="Token Accuracy (%)")
    ax_acc.set_ylabel("Token Accuracy (%)", fontsize=9.5, color="#0984e3")
    ax_acc.set_ylim(0, 108)

    l1, lb1 = ax_curve.get_legend_handles_labels()
    l2, lb2 = ax_acc.get_legend_handles_labels()
    ax_curve.legend(l1 + l2, lb1 + lb2, fontsize=8.5, loc="center right", frameon=True)

    _save_figure(fig, "Figure_12_20", save_dir)
    return fig


def generate_figure_12_21(save_dir: str | None = None) -> plt.Figure:
    """Figure 12.21: Low-Rank Adaptation (LoRA) Schematic + Rank Ablation & Merge Equivalence."""
    setup_style()
    plt.rcParams["figure.autolayout"] = False

    # Run real LoRA domain-shift adaptation across ranks R in [1, 2, 4, 8]
    D = 32
    rng = np.random.default_rng(42)
    X_adapt = rng.normal(size=(64, D))
    # Target adaptation = frozen W0 + rank-4 true domain delta
    base_lora = LoRALinear(D, D, rank=4, alpha=8.0, seed=42)
    W0_ref = base_lora.W_0.copy()
    U_true = rng.normal(0.0, 0.35, size=(D, 4))
    V_true = rng.normal(0.0, 0.35, size=(4, D))
    Y_target = X_adapt @ (W0_ref + U_true @ V_true)

    ranks = [1, 2, 4, 8]
    loss_curves: dict[int, list[float]] = {}
    final_mses: list[float] = []
    param_ratios: list[float] = []
    merge_errors: list[float] = []

    for r in ranks:
        adapter = LoRALinear(D, D, rank=r, alpha=float(2 * r), seed=42)
        adapter.W_0 = W0_ref.copy()
        hist = adapter.fit_adapter(X_adapt, Y_target, epochs=70, lr=3e-2)
        loss_curves[r] = hist
        final_mses.append(hist[-1])
        param_ratios.append(100.0 * (2 * D * r) / float(D * D))
        out_unmerged = adapter.forward(X_adapt)
        out_merged = X_adapt @ adapter.merge_weights()
        merge_errors.append(float(np.max(np.abs(out_unmerged - out_merged))))

    fig, (ax_diag, ax_loss, ax_trade) = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=300, layout="constrained")
    fig.suptitle("Figure 12.21: Low-Rank Adaptation (LoRA) — Architecture, Rank Ablation & Merge Precision", fontsize=12.2, fontweight="bold")

    # Left: Schematic
    ax_diag.set_xlim(-0.2, 7.6)
    ax_diag.set_ylim(-0.2, 4.8)
    ax_diag.axis("off")
    ax_diag.set_title("(a) Parallel LoRA Branch (Eq. 12.36)", fontsize=10.5, pad=6)

    _draw_arch_box(ax_diag, 0.1, 1.6, 1.0, 1.5, "$X$", "#2c3e50", "#eaecee", 10)
    _draw_arch_box(ax_diag, 2.0, 2.75, 2.2, 1.4, "$W_0$ (Frozen)\n$(D \\times D)$", "#2980b9", "#ebf5fb", 9)
    _draw_arch_box(ax_diag, 1.8, 0.45, 0.9, 1.3, "$A$\n$(D\\times R)$", "#e67e22", "#fef5e7", 8.5)
    _draw_arch_box(ax_diag, 3.2, 0.65, 1.3, 0.9, "$B$\n$(R\\times D)$", "#27ae60", "#eafaf1", 8.5)
    ax_diag.annotate("", xy=(3.2, 1.1), xytext=(2.7, 1.1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.annotate("", xy=(2.0, 3.45), xytext=(1.1, 2.5), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    ax_diag.annotate("", xy=(1.8, 1.1), xytext=(1.1, 2.1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2c3e50"))
    _draw_arch_box(ax_diag, 4.9, 2.0, 0.65, 0.7, "$+$", "#8e44ad", "#f4ecf7", 12)
    ax_diag.annotate("", xy=(4.9, 2.5), xytext=(4.2, 3.45), arrowprops=dict(arrowstyle="->", lw=1.3, color="#2980b9"))
    ax_diag.annotate("", xy=(4.9, 2.2), xytext=(4.5, 1.1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#27ae60"))
    _draw_arch_box(ax_diag, 6.1, 1.6, 1.2, 1.5, "$Y$", "#c0392b", "#fadbd8", 10)
    ax_diag.annotate("", xy=(6.1, 2.35), xytext=(5.55, 2.35), arrowprops=dict(arrowstyle="->", lw=1.5, color="#c0392b"))
    ax_diag.text(3.8, 0.05, r"Inference merge: $\widehat{W} = W_0 + \frac{\alpha}{R}AB$", ha="center", fontsize=8.8, style="italic", color="#2c3e50")

    # Middle: Loss curves across ranks
    colors = {1: "#636e72", 2: "#e67e22", 4: "#0984e3", 8: "#00b894"}
    for r in ranks:
        ax_loss.semilogy(loss_curves[r], lw=2.0, color=colors[r], label=f"Rank R={r} ({2*D*r}/{D*D} params)")
    ax_loss.set_title("(b) Adaptation Loss by Rank $R$", fontsize=10.5, pad=6)
    ax_loss.set_xlabel("Adam Step", fontsize=9.5)
    ax_loss.set_ylabel("Adaptation MSE (log scale)", fontsize=9.5)
    ax_loss.legend(fontsize=8, loc="lower left", frameon=True)
    ax_loss.grid(True, alpha=0.3, ls="--")

    # Right: Parameter ratio vs Final MSE
    ax_trade.plot(param_ratios, final_mses, "-o", color="#0984e3", lw=2.0, ms=6.5)
    for r, pr, mse_v in zip(ranks, param_ratios, final_mses):
        ax_trade.annotate(f"R={r}", (pr, mse_v), textcoords="offset points", xytext=(6, 5), fontsize=8.5)
    ax_trade.set_yscale("log")
    ax_trade.set_title(f"(c) Params % vs. MSE (Max merge err: {max(merge_errors):.1e})", fontsize=10.2, pad=6)
    ax_trade.set_xlabel("Trainable Parameters (% of Full $W_0$)", fontsize=9.5)
    ax_trade.set_ylabel("Final Adaptation MSE (log)", fontsize=9.5)
    ax_trade.grid(True, alpha=0.3, ls="--")

    _save_figure(fig, "Figure_12_21", save_dir)
    return fig
