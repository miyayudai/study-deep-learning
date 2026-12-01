"""Tests for Chapter 20 Section 20.4: Guided Diffusion."""

import inspect
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

import common.guided_diffusion as gd_module
from common.forward_encoder import LinearNoiseSchedule
from common.guided_diffusion import (
    ClassifierFreeGuidedModel,
    ClassifierGuidedDiffusion,
    TimeConditionedClassifier,
    generate_all_section_20_4_figures,
    generate_figure_20_8,
    generate_figure_20_9,
    make_2d_multimodal_dataset,
)
from common.reverse_decoder import DiffusionModel


class TestTimeConditionedClassifier:
    """Test suite for analytical input/parameter gradients and training of TimeConditionedClassifier."""

    def test_classifier_analytical_gradient_check_and_fit(self):
        clf = TimeConditionedClassifier(data_dim=2, num_classes=3, hidden_dim=32, random_state=42)
        z = np.array([[0.4, -0.7], [-1.1, 0.8], [0.2, 1.3]], dtype=np.float64)
        t = np.array([5, 12, 20])
        y = np.array([1, 0, 2])

        # 1. Analytical input gradient d log p(y | z_t, t) / d z_t vs centered finite differences
        eps = 1e-5
        for target_cls in range(3):
            ana_grad = clf.input_gradient(z, t, target_class=target_cls)
            num_grad = np.zeros_like(z)
            for d in range(z.shape[1]):
                z_pos = z.copy()
                z_pos[:, d] += eps
                z_neg = z.copy()
                z_neg[:, d] -= eps
                lp_pos = clf.log_prob(z_pos, t, target_cls)
                lp_neg = clf.log_prob(z_neg, t, target_cls)
                num_grad[:, d] = (lp_pos - lp_neg) / (2.0 * eps)
            np.testing.assert_allclose(ana_grad, num_grad, atol=1e-5, rtol=1e-4)

        # 2. Analytical parameter gradients vs finite differences
        _, ana_param_grads = clf.compute_loss_and_grads(z, t, y)
        rng = np.random.default_rng(7)
        for param, ana_g in zip(clf.parameters(), ana_param_grads):
            for _ in range(4):
                idx = tuple(int(rng.integers(0, s)) for s in param.shape)
                orig = param[idx]
                param[idx] = orig + eps
                loss_pos, _ = clf.compute_loss_and_grads(z, t, y)
                param[idx] = orig - eps
                loss_neg, _ = clf.compute_loss_and_grads(z, t, y)
                param[idx] = orig
                num_g = (loss_pos - loss_neg) / (2.0 * eps)
                assert abs(ana_g[idx] - num_g) < 1e-5

        # 3. Fitting on 2D multimodal dataset lowers loss & achieves >85% low-noise accuracy
        X, y_data, _ = make_2d_multimodal_dataset(n_per_class=100, random_state=42)
        schedule = LinearNoiseSchedule(T=30, beta_min=1e-4, beta_max=0.02)
        history = clf.fit(X, y_data, schedule=schedule, epochs=35, batch_size=64, lr=5e-3, random_state=42)
        assert history[-1] < history[0] * 0.5
        probs = clf.predict_proba(X, t=1)
        acc = float(np.mean(np.argmax(probs, axis=-1) == y_data))
        assert acc > 0.85


class TestClassifierGuidance:
    """Test suite for classifier guidance, RePaint inpainting, and guidance interval."""

    def test_classifier_gradient_and_guided_noise(self):
        diff = DiffusionModel(data_dim=2, T=20, random_state=42)

        def classifier_log_prob(z, t, y):
            return z[:, 0] if y == 0 else -z[:, 0]

        guided_diff = ClassifierGuidedDiffusion(diff, classifier_log_prob)
        z = np.array([[1.0, 0.0], [-1.0, 0.0]])
        grad_0 = guided_diff.classifier_gradient(z, t=10, y=0)
        grad_1 = guided_diff.classifier_gradient(z, t=10, y=1)

        assert grad_0[0, 0] > 0.0
        assert grad_1[0, 0] < 0.0

    def test_analytical_classifier_grad_fn_matches_finite_diff(self):
        diff = DiffusionModel(data_dim=2, T=20, random_state=42)
        clf = TimeConditionedClassifier(data_dim=2, num_classes=3, hidden_dim=32, random_state=11)

        guided_num = ClassifierGuidedDiffusion(diff, clf.log_prob)
        guided_ana = ClassifierGuidedDiffusion(diff, clf.log_prob, classifier_grad_fn=clf.input_gradient)

        z = np.array([[0.3, -0.5], [-0.8, 0.4]])
        np.testing.assert_allclose(
            guided_ana.classifier_gradient(z, t=5, y=1),
            guided_num.classifier_gradient(z, t=5, y=1, eps=1e-5),
            atol=1e-5,
            rtol=1e-4,
        )

    def test_guided_sampling_and_inpainting(self):
        diff = DiffusionModel(data_dim=2, T=10, random_state=42)
        guided_diff = ClassifierGuidedDiffusion(diff, lambda z, t, y: z[:, 0])

        samples = guided_diff.sample_guided(num_samples=4, target_class=0, gamma=2.0, random_state=42)
        assert samples.shape == (4, 2)
        assert not np.any(np.isnan(samples))

        img = np.array([[2.0, 2.0]])
        mask = np.array([[1.0, 0.0]])
        inpainted = guided_diff.inpaint(img, mask, random_state=42)
        assert inpainted.shape == (1, 2)
        assert inpainted[0, 0] == pytest.approx(2.0, abs=1e-4)

    def test_inpaint_known_region_and_repaint_harmonization(self):
        diff = DiffusionModel(data_dim=8, T=12, random_state=42)
        guided_diff = ClassifierGuidedDiffusion(diff, lambda z, t, y: np.zeros(len(z)))

        img = np.linspace(-0.8, 0.8, 8).reshape(1, 8)
        mask = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]])

        out_naive = guided_diff.inpaint(img, mask, n_resample=1, random_state=123)
        out_repaint, traj = guided_diff.inpaint(
            img, mask, n_resample=3, jump_length=1, return_trajectory=True, random_state=123
        )

        assert np.all(np.isfinite(out_naive))
        assert np.all(np.isfinite(out_repaint))
        assert traj.shape == (13, 1, 8)

        known_idx = mask[0] == 1.0
        np.testing.assert_allclose(out_naive[0, known_idx], img[0, known_idx], atol=1e-5)
        np.testing.assert_allclose(out_repaint[0, known_idx], img[0, known_idx], atol=1e-5)

    def test_guidance_interval_runs_cleanly(self):
        diff = DiffusionModel(data_dim=2, T=10, random_state=42)
        guided_diff = ClassifierGuidedDiffusion(diff, lambda z, t, y: z[:, 0])
        samples, traj = guided_diff.sample_guided(
            num_samples=5, target_class=0, gamma=3.0, guidance_interval=(2, 8), return_trajectory=True, random_state=42
        )
        assert samples.shape == (5, 2)
        assert traj.shape == (11, 5, 2)
        assert np.all(np.isfinite(samples))


class TestClassifierFreeGuidance:
    """Test suite for Classifier-Free Guidance (CFG) training, gradients, and invariants."""

    def test_cfg_gamma_and_negative_prompting_invariants(self):
        cfg_model = ClassifierFreeGuidedModel(data_dim=2, num_classes=2, T=10, random_state=42)
        z = np.array([[0.5, -0.5], [-0.3, 0.8]])
        t = np.array([5, 5])

        eps_c0, _ = cfg_model.forward(z, t, np.array([0, 0]))
        eps_c1, _ = cfg_model.forward(z, t, np.array([1, 1]))
        eps_uncond, _ = cfg_model.forward(z, t, np.array([2, 2]))

        # Check gamma=0 and gamma=1 and Eq. (20.36) == Eq. (20.37)
        np.testing.assert_allclose(
            cfg_model.predict_guided_noise(z, t, target_class=0, gamma=0.0),
            eps_uncond,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            cfg_model.predict_guided_noise(z, t, target_class=0, gamma=1.0),
            eps_c0,
            atol=1e-12,
        )
        for gamma in [0.5, 2.5, 5.0]:
            eq_36 = cfg_model.predict_guided_noise(z, t, target_class=0, gamma=gamma)
            eq_37 = (1.0 - gamma) * eps_uncond + gamma * eps_c0
            np.testing.assert_allclose(eq_36, eq_37, atol=1e-12)

        # Negative prompting shifts away from negative class
        neg_guided = cfg_model.predict_guided_noise(z, t, target_class=0, gamma=2.0, negative_class=1)
        expected_neg = eps_c1 + 2.0 * (eps_c0 - eps_c1)
        np.testing.assert_allclose(neg_guided, expected_neg, atol=1e-12)

        samples = cfg_model.sample_guided(
            num_samples=4, target_class=0, gamma=2.5, guidance_interval=(2, 8), random_state=42
        )
        assert samples.shape == (4, 2)
        assert np.all(np.isfinite(samples))

    def test_cfg_analytical_vs_numerical_gradient(self):
        cfg = ClassifierFreeGuidedModel(data_dim=2, num_classes=3, T=10, hidden_dim=24, p_uncond=0.2, random_state=42)
        rng = np.random.default_rng(19)
        x = rng.normal(size=(5, 2))
        y = np.array([0, 1, 2, 0, 1])
        t = np.array([2, 4, 6, 8, 5])
        noise = rng.normal(size=(5, 2))
        drop_mask = np.array([False, False, True, False, False])

        _, ana_grads = cfg.compute_training_loss(x, y, t=t, noise=noise, drop_mask=drop_mask)
        assert len(ana_grads) == 7  # W1, b1, W2, b2, W3, b3, class_embeddings

        eps = 1e-5
        for param_idx, (param, ana_g) in enumerate(zip(cfg.parameters(), ana_grads)):
            # Check several coordinates (and every row of class_embeddings)
            checks = 6 if param_idx == 6 else 4
            for c in range(checks):
                if param_idx == 6:
                    r_idx = c % param.shape[0]
                    c_idx = int(rng.integers(0, param.shape[1]))
                    idx = (r_idx, c_idx)
                else:
                    idx = tuple(int(rng.integers(0, s)) for s in param.shape)
                orig = param[idx]
                param[idx] = orig + eps
                loss_pos, _ = cfg.compute_training_loss(x, y, t=t, noise=noise, drop_mask=drop_mask)
                param[idx] = orig - eps
                loss_neg, _ = cfg.compute_training_loss(x, y, t=t, noise=noise, drop_mask=drop_mask)
                param[idx] = orig
                num_g = (loss_pos - loss_neg) / (2.0 * eps)
                assert abs(ana_g[idx] - num_g) < 1e-5, f"Param {param_idx} idx {idx}: ana={ana_g[idx]} vs num={num_g}"

    def test_cfg_fit_loss_decreases_and_conditional_separation(self):
        X, y, centers = make_2d_multimodal_dataset(n_per_class=120, random_state=42)
        cfg = ClassifierFreeGuidedModel(data_dim=2, num_classes=3, T=30, hidden_dim=64, p_uncond=0.2, random_state=42)
        history = cfg.fit(X, y, epochs=75, batch_size=64, lr=5e-3, random_state=42)

        assert history[-1] < history[0] * 0.75

        s0 = cfg.sample_guided(num_samples=80, target_class=0, gamma=3.0, random_state=10)
        s1 = cfg.sample_guided(num_samples=80, target_class=1, gamma=3.0, random_state=11)
        mean0 = np.mean(s0, axis=0)
        mean1 = np.mean(s1, axis=0)

        assert np.linalg.norm(mean0 - centers[0]) < np.linalg.norm(mean0 - centers[1])
        assert np.linalg.norm(mean1 - centers[1]) < np.linalg.norm(mean1 - centers[0])


class TestSection204Figures:
    """Test suite for simulation-driven Section 20.4 figure generation (Figures 20.8, 20.9)."""

    def test_no_static_asset_dependency(self):
        src = inspect.getsource(gd_module)
        assert "common/assets" not in src
        assert "ch20_fig_" not in src
        assert "PIL" not in src

    def test_all_section_20_4_figures_generate(self):
        figs = generate_all_section_20_4_figures()
        assert len(figs) == 2
        assert "fig_20_8.png" in figs
        assert "fig_20_9.png" in figs
        for fig in figs.values():
            plt.close(fig)

        base_dir = os.path.dirname(os.path.dirname(__file__))
        for fname in ["fig_20_8.png", "fig_20_9.png"]:
            p1 = os.path.join(base_dir, "20", "result", fname)
            p2 = os.path.join(base_dir, "result", fname)
            assert os.path.exists(p1), f"Missing {p1}"
            assert os.path.exists(p2), f"Missing {p2}"
            assert os.path.getsize(p1) > 10_000
            assert os.path.getsize(p2) > 10_000
