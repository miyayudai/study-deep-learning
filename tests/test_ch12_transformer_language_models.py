"""
Tests for Chapter 12 Section 12.3: Transformer Language Models
Bishop & Bishop (2024), Deep Learning: Foundations and Concepts
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.attention import MultiHeadAttention
from common.transformer_language_models import (
    CrossAttention,
    DecoderTransformerBlock,
    EncoderTransformerBlock,
    GPTDecoderModel,
    GroupedQueryAttention,
    KVCache,
    LoRALinear,
    MaskedLanguageModel,
    RotaryPositionalEmbedding,
    Seq2SeqTransformer,
    TextGenerationSampler,
    generate_figure_12_15,
    generate_figure_12_16,
    generate_figure_12_17,
    generate_figure_12_18,
    generate_figure_12_19,
    generate_figure_12_20,
    generate_figure_12_21,
)


class TestDecoderAndCrossAttention:
    def test_decoder_causal_mask_exact_zero(self):
        T, d_model, num_heads = 6, 16, 2
        rng = np.random.default_rng(42)
        X = rng.normal(size=(T, d_model))

        block = DecoderTransformerBlock(d_model=d_model, num_heads=num_heads, seed=42)
        out, A = block.forward(X)

        assert out.shape == (T, d_model)
        assert A.shape == (num_heads, T, T)

        # Upper triangular of A must be strictly 0.0 (-np.inf mask)
        for h in range(num_heads):
            for i in range(T):
                for j in range(i + 1, T):
                    assert A[h, i, j] == 0.0
                np.testing.assert_allclose(np.sum(A[h, i, : i + 1]), 1.0, atol=1e-12)

    def test_causal_lookahead_invariance(self):
        """Modifying future token X[3] must NOT change output at steps 0, 1, 2."""
        T, d_model, num_heads = 4, 16, 2
        rng = np.random.default_rng(42)
        X1 = rng.normal(size=(T, d_model))
        X2 = X1.copy()
        X2[3] += 100.0

        block = DecoderTransformerBlock(d_model=d_model, num_heads=num_heads, seed=42)
        out1, _ = block.forward(X1)
        out2, _ = block.forward(X2)

        np.testing.assert_allclose(out1[:3], out2[:3], atol=1e-12)

    def test_kv_cache_exact_equivalence(self):
        """Incremental decoding with KVCache matches full-sequence forward logits to <1e-12."""
        gpt = GPTDecoderModel(vocab_size=12, d_model=16, num_heads=2, num_layers=2, seed=42)
        tokens = [1, 3, 5, 7, 4, 9]

        full_logits, _ = gpt.forward(tokens)

        kv = KVCache(num_layers=2)
        step_logits = []
        for pos, tok in enumerate(tokens):
            lg = gpt.forward_step(tok, pos=pos, kv_cache=kv)
            step_logits.append(lg)
        step_logits_arr = np.stack(step_logits, axis=0)

        assert kv.seq_len(0) == len(tokens)
        assert kv.seq_len(1) == len(tokens)
        np.testing.assert_allclose(step_logits_arr, full_logits, atol=1e-12)

    def test_cross_attention(self):
        T_dec, T_enc, d_model, num_heads = 3, 5, 16, 2
        rng = np.random.default_rng(42)
        Y_dec = rng.normal(size=(T_dec, d_model))
        Z_enc = rng.normal(size=(T_enc, d_model))

        cross = CrossAttention(d_model=d_model, num_heads=num_heads, seed=42)
        out, A = cross.forward(Y_dec, Z_enc)

        assert out.shape == (T_dec, d_model)
        assert A.shape == (num_heads, T_dec, T_enc)
        for h in range(num_heads):
            np.testing.assert_allclose(np.sum(A[h], axis=-1), np.ones(T_dec), atol=1e-12)


class TestTrainableModels:
    def test_gpt_mlm_seq2seq_training_loss_decreases(self):
        # 1. GPTDecoderModel
        seqs = [[1, 3, 4, 6, 2], [1, 3, 5, 7, 2], [1, 3, 4, 7, 2]]
        gpt = GPTDecoderModel(vocab_size=10, d_model=16, num_heads=2, num_layers=1, seed=42)
        gpt_losses = gpt.fit(seqs, epochs=30, lr=3e-2, seed=42)
        assert gpt_losses[-1] < gpt_losses[0] * 0.5

        gen_seq, probs = gpt.generate([1, 3], max_new_tokens=3, strategy="greedy", use_kv_cache=True)
        assert len(gen_seq) == 5
        assert len(probs) == 3

        # 2. MaskedLanguageModel
        mlm = MaskedLanguageModel(vocab_size=10, d_model=16, num_heads=2, mask_token_id=0, seed=42)
        mlm_losses = mlm.fit(seqs, epochs=35, lr=3e-2, seed=42)
        assert mlm_losses[-1] < mlm_losses[0] * 0.6

        # 3. Seq2SeqTransformer (reversal)
        src = [[3, 4, 5], [5, 4, 3], [3, 5, 4]]
        tgt_in = [[1, 5, 4, 3], [1, 3, 4, 5], [1, 4, 5, 3]]
        tgt_out = [[5, 4, 3, 2], [3, 4, 5, 2], [4, 5, 3, 2]]
        s2s = Seq2SeqTransformer(vocab_size=8, d_model=16, num_heads=2, seed=42)
        s2s_losses, s2s_accs = s2s.fit(src, tgt_in, tgt_out, epochs=45, lr=3e-2, seed=42)
        assert s2s_losses[-1] < s2s_losses[0] * 0.5
        assert s2s_accs[-1] > s2s_accs[0]


class TestTextGenerationSampling:
    def test_greedy_and_temperature(self):
        logits = np.array([1.0, 5.0, 2.0, 0.5])
        best_token = TextGenerationSampler.greedy_search(logits)
        assert best_token == 1

        t_token = TextGenerationSampler.sample_temperature(logits, temperature=1e-3, seed=42)
        assert t_token == 1

    def test_top_k_and_top_p(self):
        logits = np.array([10.0, 9.0, 1.0, 0.5, 0.1])
        rng = np.random.default_rng(7)
        for _ in range(10):
            k_token = TextGenerationSampler.sample_top_k(logits, k=2, seed=rng)
            assert k_token in [0, 1]

        for _ in range(10):
            p_token = TextGenerationSampler.sample_top_p(logits, p=0.8, seed=rng)
            assert p_token in [0, 1]

    def test_sampler_edge_cases_and_rng(self):
        logits = np.array([1.0, 4.0, 2.0, 0.5])
        assert TextGenerationSampler.sample_top_k(logits, k=1, seed=42) == 1
        assert TextGenerationSampler.sample_top_p(logits, p=0.0, seed=42) == 1
        tok_full = TextGenerationSampler.sample_top_p(logits, p=1.0, seed=42)
        assert 0 <= tok_full < len(logits)

        # Generator state progression yields non-identical samples on uniform logits
        uni_logits = np.zeros(20)
        rng = np.random.default_rng(123)
        draws = [TextGenerationSampler.sample_temperature(uni_logits, temperature=1.0, seed=rng) for _ in range(12)]
        assert len(set(draws)) > 1

    def test_beam_search(self):
        def mock_step_fn(seq):
            last = seq[-1]
            if last == 0:
                return np.array([0.1, 5.0, 0.2])
            return np.array([5.0, 0.1, 0.2])

        beams = TextGenerationSampler.beam_search(
            mock_step_fn, start_tokens=[0], beam_width=2, max_steps=4
        )
        assert len(beams) == 2
        best_seq, _ = beams[0]
        assert best_seq == [0, 1, 0, 1, 0]
        assert beams[0][1] >= beams[1][1]

        # beam_width=1 matches greedy rollout
        b1 = TextGenerationSampler.beam_search(mock_step_fn, start_tokens=[0], beam_width=1, max_steps=4)
        assert b1[0][0] == [0, 1, 0, 1, 0]

        # EOS freezing with length penalty
        beams_eos = TextGenerationSampler.beam_search(
            lambda seq: np.array([0.0, 0.0, 6.0]),
            start_tokens=[0],
            beam_width=2,
            max_steps=4,
            eos_token_id=2,
            length_penalty=0.7,
        )
        assert beams_eos[0][0] == [0, 2]


class TestModernLLMPrimitives:
    def test_rope_relative_position_invariance(self):
        rope = RotaryPositionalEmbedding(dim=16)
        rng = np.random.default_rng(42)
        q = rng.normal(size=(1, 16))
        k = rng.normal(size=(1, 16))

        for m, n in [(7, 2), (15, 4), (3, 11)]:
            q_rot = rope.apply(q, positions=np.array([m]))
            k_rot = rope.apply(k, positions=np.array([n]))
            q_rel = rope.apply(q, positions=np.array([m - n]))
            lhs = float(np.sum(q_rot * k_rot))
            rhs = float(np.sum(q_rel * k))
            assert lhs == pytest.approx(rhs, abs=1e-12)

    def test_gqa_reduces_to_mha_and_mqa_valid(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(6, 16))

        mha = MultiHeadAttention(d_model=16, num_heads=4, seed=42)
        gqa_full = GroupedQueryAttention(d_model=16, num_q_heads=4, num_kv_heads=4, seed=42)
        gqa_full.W_Q = mha.W_Q.copy()
        gqa_full.W_K = mha.W_K.copy()
        gqa_full.W_V = mha.W_V.copy()
        gqa_full.W_O = mha.W_O.copy()

        out_mha, A_mha = mha.forward(X)
        out_gqa, A_gqa = gqa_full.forward(X)
        np.testing.assert_allclose(out_gqa, out_mha, atol=1e-12)
        np.testing.assert_allclose(A_gqa, A_mha, atol=1e-12)
        assert gqa_full.kv_cache_ratio() == pytest.approx(1.0)

        # MQA (num_kv_heads = 1)
        mqa = GroupedQueryAttention(d_model=16, num_q_heads=4, num_kv_heads=1, seed=42)
        out_mqa, A_mqa = mqa.forward(X)
        assert out_mqa.shape == (6, 16)
        assert A_mqa.shape == (4, 6, 6)
        np.testing.assert_allclose(np.sum(A_mqa, axis=-1), np.ones((4, 6)), atol=1e-12)
        assert mqa.kv_cache_ratio() == pytest.approx(0.25)


class TestLoRA:
    def test_lora_initialization_and_forward(self):
        N, D, R = 4, 32, 4
        rng = np.random.default_rng(42)
        X = rng.normal(size=(N, D))

        lora = LoRALinear(in_features=D, out_features=D, rank=R, alpha=16.0, seed=42)
        out_init = lora.forward(X)
        expected_base = X @ lora.W_0
        np.testing.assert_allclose(out_init, expected_base, atol=1e-12)

        lora.B = rng.normal(size=(R, D))
        out_adapted = lora.forward(X)
        assert not np.allclose(out_adapted, expected_base, atol=1e-3)

        W_hat = lora.merge_weights()
        merged_out = X @ W_hat
        np.testing.assert_allclose(out_adapted, merged_out, atol=1e-12)

    def test_lora_gradient_check_frozen_w0_and_merge(self):
        N, D_in, D_out, R = 5, 8, 6, 2
        rng = np.random.default_rng(7)
        X = rng.normal(size=(N, D_in))
        Y_tgt = rng.normal(size=(N, D_out))

        lora = LoRALinear(in_features=D_in, out_features=D_out, rank=R, alpha=4.0, seed=7)
        lora.B = rng.normal(0.0, 0.2, size=(R, D_out))
        W0_before = lora.W_0.copy()

        def eval_loss(X_in):
            pred, cache = lora.forward_with_cache(X_in)
            diff = pred - Y_tgt
            loss = float(np.mean(diff ** 2))
            grad_out = (2.0 / (N * D_out)) * diff
            return loss, grad_out, cache

        _, grad_out, cache = eval_loss(X)
        dX_ana, dA_ana, dB_ana = lora.backward(grad_out, cache)

        eps = 1e-6
        for arr, ana in [(X, dX_ana), (lora.A, dA_ana), (lora.B, dB_ana)]:
            for _ in range(5):
                idx = tuple(int(rng.integers(0, s)) for s in arr.shape)
                orig = arr[idx]
                arr[idx] = orig + eps
                lp, _, _ = eval_loss(X)
                arr[idx] = orig - eps
                ln, _, _ = eval_loss(X)
                arr[idx] = orig
                num_g = (lp - ln) / (2.0 * eps)
                assert abs(ana[idx] - num_g) < 1e-5

        # Train LoRA and verify W0 stays bitwise frozen and merge matches
        losses = lora.fit_adapter(X, Y_tgt, epochs=40, lr=3e-2)
        assert losses[-1] < losses[0] * 0.5
        assert np.array_equal(W0_before, lora.W_0)
        np.testing.assert_allclose(lora.forward(X), X @ lora.merge_weights(), atol=1e-12)


class TestFigureGenerators:
    @pytest.mark.parametrize(
        "fig_func",
        [
            generate_figure_12_15,
            generate_figure_12_16,
            generate_figure_12_17,
            generate_figure_12_18,
            generate_figure_12_19,
            generate_figure_12_20,
            generate_figure_12_21,
        ],
    )
    def test_figure_generation(self, fig_func, tmp_path):
        fig = fig_func(save_dir=str(tmp_path))
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
