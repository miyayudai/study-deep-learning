r"""Guided Diffusion and Conditional Generation (Chapter 20, Section 20.4).

This module implements conditional guidance mechanisms for diffusion models
from Bishop & Bishop (2024), "Deep Learning: Foundations and Concepts":
- Classifier Guidance (Section 20.4.1, Eq. 20.32 - 20.35, Dhariwal & Nichol 2021)
- Diffusion Inpainting & RePaint Harmonization (Figure 20.8, Lugmayr et al. 2022)
- Classifier-Free Guidance (CFG, Section 20.4.2, Eq. 20.36, 20.37, Ho & Salimans 2021)
- Modern Extensions: Guidance Interval (Kynkäänniemi et al. 2024) & Negative Prompting
- Simulation-driven 300 DPI multi-panel reproductions of Figures 20.8 and 20.9
"""

from __future__ import annotations

import os
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, norm

from .forward_encoder import CosineNoiseSchedule, LinearNoiseSchedule, NoiseSchedule
from .reverse_decoder import DiffusionModel, TimeConditionedMLP, sinusoidal_time_embedding


# =====================================================================
# Numerical & RNG Utilities
# =====================================================================

def _resolve_rng(
    random_state: int | np.random.Generator | None = None,
) -> np.random.Generator:
    """Resolve an integer seed, Generator, or None into a NumPy Generator."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable SiLU (Swish) activation y = x * sigmoid(x) and sigmoid."""
    x_clip = np.clip(x, -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-x_clip))
    return x * sig, sig


def _silu_grad(x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Analytical derivative of SiLU: sig + x * sig * (1 - sig)."""
    return sig * (1.0 + x * (1.0 - sig))


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax along the specified axis."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    shifted = logits - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along the specified axis."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(logits - max_val)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# =====================================================================
# Synthetic Datasets for Real Training & Visualisation
# =====================================================================

def make_2d_multimodal_dataset(
    n_per_class: int = 250,
    random_state: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 3-class 2D anisotropic Gaussian mixture dataset.

    Returns
    -------
    X : np.ndarray of shape (3 * n_per_class, 2)
    y : np.ndarray of shape (3 * n_per_class,)
    centers : np.ndarray of shape (3, 2)
    """
    rng = _resolve_rng(random_state)
    centers = np.array([
        [-1.35, -0.85],
        [1.35, -0.75],
        [0.0, 1.45],
    ], dtype=np.float64)
    covs = [
        np.array([[0.12, 0.04], [0.04, 0.10]]),
        np.array([[0.11, -0.04], [-0.04, 0.12]]),
        np.array([[0.14, 0.0], [0.0, 0.08]]),
    ]
    xs, ys = [], []
    for k in range(3):
        pts = rng.multivariate_normal(centers[k], covs[k], size=n_per_class)
        xs.append(pts)
        ys.append(np.full(n_per_class, k, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys), centers


def make_structured_patch_dataset(
    n_samples: int = 600,
    size: int = 8,
    random_state: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate normalized 8x8 continuous geometric patches (cross, ring, diagonal).

    Values are scaled into [-1, 1] for diffusion training.
    """
    rng = _resolve_rng(random_state)
    coords = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    patches = np.zeros((n_samples, size * size), dtype=np.float64)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 3
        labels[i] = cls
        dx = rng.uniform(-0.10, 0.10)
        dy = rng.uniform(-0.10, 0.10)
        x_s, y_s = xx - dx, yy - dy

        if cls == 0:
            # Smooth cross / plus pattern
            arm1 = np.exp(-((x_s / 0.28) ** 2))
            arm2 = np.exp(-((y_s / 0.28) ** 2))
            img = np.maximum(arm1, arm2)
        elif cls == 1:
            # Concentric ring
            r = np.sqrt(x_s ** 2 + y_s ** 2)
            img = np.exp(-(((r - 0.58) / 0.24) ** 2))
        else:
            # Smooth diagonal band + secondary stripe
            d = (x_s - y_s) / np.sqrt(2.0)
            img = np.exp(-((d / 0.28) ** 2)) + 0.45 * np.exp(-(((np.abs(d) - 0.85) / 0.22) ** 2))
            img = np.clip(img, 0.0, 1.0)

        scale = rng.uniform(0.85, 1.0)
        img = 2.0 * (img * scale) - 1.0
        img += rng.normal(0.0, 0.03, size=img.shape)
        patches[i] = np.clip(img, -1.0, 1.0).ravel()

    return patches, labels


# =====================================================================
# Time-Dependent Classifier (Analytical Input & Parameter Gradients)
# =====================================================================

class TimeConditionedClassifier:
    r"""Time-dependent classifier :math:`p_\phi(y \mid \mathbf{z}_t, t)` for Classifier Guidance.

    Uses smooth SiLU hidden activations so both parameter gradients and spatial
    input gradients :math:`\nabla_{\mathbf{z}_t} \ln p_\phi(y \mid \mathbf{z}_t, t)`
    are exact and smooth everywhere.
    """

    def __init__(
        self,
        data_dim: int,
        num_classes: int,
        hidden_dim: int = 96,
        time_embed_dim: int = 32,
        random_state: int = 42,
    ):
        self.data_dim = data_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim

        rng = _resolve_rng(random_state)
        total_in = data_dim + time_embed_dim

        self.W1 = rng.normal(0.0, np.sqrt(2.0 / total_in), size=(total_in, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes))
        self.b3 = np.zeros(num_classes, dtype=np.float64)

        self.m = [np.zeros_like(p) for p in self.parameters()]
        self.v = [np.zeros_like(p) for p in self.parameters()]
        self.step_count = 0

    def parameters(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def forward(
        self,
        z: np.ndarray,
        t: np.ndarray | int,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward pass returning logits (N, K) and activation cache."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        N = z.shape[0]
        if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
            t_arr = np.full(N, int(t))
        else:
            t_arr = np.asarray(t)

        t_emb = sinusoidal_time_embedding(t_arr, self.time_embed_dim)
        h0 = np.concatenate([z, t_emb], axis=-1)

        a1 = h0 @ self.W1 + self.b1
        h1, sig1 = _silu(a1)

        a2 = h1 @ self.W2 + self.b2
        h2, sig2 = _silu(a2)

        logits = h2 @ self.W3 + self.b3
        cache = {
            "h0": h0, "a1": a1, "h1": h1, "sig1": sig1,
            "a2": a2, "h2": h2, "sig2": sig2, "logits": logits,
        }
        return logits, cache

    def log_prob(
        self,
        z: np.ndarray,
        t: np.ndarray | int,
        target_class: int,
    ) -> np.ndarray:
        """Compute log p_phi(y = target_class | z_t, t) for each sample."""
        logits, _ = self.forward(z, t)
        log_probs = _log_softmax(logits, axis=-1)
        return log_probs[:, int(target_class)]

    def predict_proba(self, z: np.ndarray, t: np.ndarray | int) -> np.ndarray:
        """Compute class probabilities softmax(logits)."""
        logits, _ = self.forward(z, t)
        return _softmax(logits, axis=-1)

    def input_gradient(
        self,
        z: np.ndarray,
        t: np.ndarray | int,
        target_class: int,
    ) -> np.ndarray:
        r"""Compute exact analytical :math:`\nabla_{\mathbf{z}_t} \ln p_\phi(y \mid \mathbf{z}_t, t)`."""
        logits, cache = self.forward(z, t)
        probs = _softmax(logits, axis=-1)
        N = logits.shape[0]

        # d(log p_y) / d(logits) = e_y - probs
        dlogits = -probs
        dlogits[np.arange(N), int(target_class)] += 1.0

        dh2 = dlogits @ self.W3.T
        da2 = dh2 * _silu_grad(cache["a2"], cache["sig2"])
        dh1 = da2 @ self.W2.T
        da1 = dh1 * _silu_grad(cache["a1"], cache["sig1"])
        dh0 = da1 @ self.W1.T
        return dh0[:, : self.data_dim]

    def compute_loss_and_grads(
        self,
        z_t: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, list[np.ndarray]]:
        """Compute mean cross-entropy loss and analytical parameter gradients."""
        logits, cache = self.forward(z_t, t)
        N = logits.shape[0]
        log_probs = _log_softmax(logits, axis=-1)
        probs = np.exp(log_probs)

        y_int = np.asarray(y, dtype=np.int64)
        loss = float(-np.mean(log_probs[np.arange(N), y_int]))

        # d(mean_NLL) / d(logits) = (probs - one_hot(y)) / N
        dlogits = probs.copy()
        dlogits[np.arange(N), y_int] -= 1.0
        dlogits /= N

        dW3 = cache["h2"].T @ dlogits
        db3 = np.sum(dlogits, axis=0)

        dh2 = dlogits @ self.W3.T
        da2 = dh2 * _silu_grad(cache["a2"], cache["sig2"])
        dW2 = cache["h1"].T @ da2
        db2 = np.sum(da2, axis=0)

        dh1 = da2 @ self.W2.T
        da1 = dh1 * _silu_grad(cache["a1"], cache["sig1"])
        dW1 = cache["h0"].T @ da1
        db1 = np.sum(da1, axis=0)

        return loss, [dW1, db1, dW2, db2, dW3, db3]

    def update_adam(
        self,
        grads: list[np.ndarray],
        lr: float = 2e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Update parameters with Adam."""
        self.step_count += 1
        params = self.parameters()
        for i in range(len(params)):
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grads[i]
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1.0 - beta1 ** self.step_count)
            v_hat = self.v[i] / (1.0 - beta2 ** self.step_count)
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        schedule: NoiseSchedule,
        epochs: int = 40,
        batch_size: int = 64,
        lr: float = 3e-3,
        random_state: int | np.random.Generator | None = 42,
    ) -> list[float]:
        """Train classifier on noisy states z_t ~ q(z_t | x) across t in [1, T]."""
        rng = _resolve_rng(random_state)
        N = X.shape[0]
        T = schedule.T
        history: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(N)
            epoch_losses = []
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb = X[idx]
                yb = y[idx]
                bs = xb.shape[0]

                t = rng.integers(1, T + 1, size=bs)
                noise = rng.normal(size=xb.shape)
                z_t = (
                    schedule.sqrt_alphas_cumprod[t, None] * xb
                    + schedule.sqrt_one_minus_alphas_cumprod[t, None] * noise
                )
                loss, grads = self.compute_loss_and_grads(z_t, t, yb)
                self.update_adam(grads, lr=lr)
                epoch_losses.append(loss)
            history.append(float(np.mean(epoch_losses)))
        return history


# =====================================================================
# Classifier Guidance & RePaint Image Inpainting
# =====================================================================

class ClassifierGuidedDiffusion:
    r"""Classifier-Guided Diffusion (Sohl-Dickstein et al. 2015, Dhariwal & Nichol 2021).

    Uses a time-dependent classifier :math:`p_\phi(y \mid \mathbf{z}_t, t)` to guide
    the reverse diffusion process towards class :math:`y`:

    .. math::
        \tilde{\mathbf{s}}(\mathbf{z}_t, t, y) = \nabla_{\mathbf{z}_t} \ln p(\mathbf{z}_t) + \gamma \nabla_{\mathbf{z}_t} \ln p(y \mid \mathbf{z}_t) \tag{20.33} \\
        \tilde{\boldsymbol{\epsilon}}(\mathbf{z}_t, t, y) = \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t) - \gamma \sqrt{1 - \bar{\alpha}_t} \nabla_{\mathbf{z}_t} \ln p(y \mid \mathbf{z}_t) \tag{20.34}
    """

    def __init__(
        self,
        diffusion_model: DiffusionModel,
        classifier_log_prob_fn: Callable[[np.ndarray, int, int], np.ndarray],
        classifier_grad_fn: Callable[[np.ndarray, int, int], np.ndarray] | None = None,
    ):
        self.diffusion_model = diffusion_model
        self.schedule = diffusion_model.schedule
        self.classifier_log_prob_fn = classifier_log_prob_fn
        self.classifier_grad_fn = classifier_grad_fn

    def classifier_gradient(
        self,
        z_t: np.ndarray,
        t: int,
        y: int,
        eps: float = 1e-4,
    ) -> np.ndarray:
        r"""Compute :math:`\nabla_{\mathbf{z}_t} \ln p(y \mid \mathbf{z}_t, t)` analytically or via finite differences."""
        if self.classifier_grad_fn is not None:
            return self.classifier_grad_fn(z_t, t, y)

        _, D = z_t.shape
        grads = np.zeros_like(z_t)
        for d in range(D):
            z_pos = z_t.copy()
            z_pos[:, d] += eps
            z_neg = z_t.copy()
            z_neg[:, d] -= eps

            lp_pos = self.classifier_log_prob_fn(z_pos, t, y)
            lp_neg = self.classifier_log_prob_fn(z_neg, t, y)
            grads[:, d] = (lp_pos - lp_neg) / (2.0 * eps)
        return grads

    def sample_guided(
        self,
        num_samples: int,
        target_class: int,
        gamma: float = 1.5,
        guidance_interval: tuple[int, int] | None = None,
        return_trajectory: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Generate samples conditioned on target_class using classifier guidance (Eq. 20.34 - 20.35)."""
        rng = _resolve_rng(random_state)
        z = rng.normal(size=(num_samples, self.diffusion_model.data_dim))
        trajectory = [z.copy()] if return_trajectory else None

        for t in range(self.diffusion_model.T, 0, -1):
            alpha_t = self.schedule.alphas[t]
            beta_t = self.schedule.betas[t]
            sqrt_one_minus_alpha_bar = self.schedule.sqrt_one_minus_alphas_cumprod[t]

            t_vec = np.full(num_samples, t)
            pred_noise, _ = self.diffusion_model.model.forward(z, t_vec)

            active_gamma = gamma
            if guidance_interval is not None:
                t_min, t_max = guidance_interval
                if not (t_min <= t <= t_max):
                    active_gamma = 0.0

            if active_gamma != 0.0:
                class_grad = self.classifier_gradient(z, t, target_class)
                guided_noise = pred_noise - active_gamma * sqrt_one_minus_alpha_bar * class_grad
            else:
                guided_noise = pred_noise

            mean = (1.0 / np.sqrt(alpha_t)) * (
                z - (beta_t / sqrt_one_minus_alpha_bar) * guided_noise
            )

            if t > 1:
                sigma_t = np.sqrt(self.schedule.posterior_variance[t])
                z = mean + sigma_t * rng.normal(size=z.shape)
            else:
                z = mean

            if trajectory is not None:
                trajectory.append(z.copy())

        if trajectory is not None:
            return z, np.array(trajectory)
        return z

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        n_resample: int = 1,
        jump_length: int = 1,
        return_trajectory: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Perform diffusion image inpainting / restoration (Figure 20.8).

        Supports standard single-pass replacement (``n_resample=1``) as well as
        RePaint-style resampling harmonization (``n_resample > 1``; Lugmayr et al. 2022)
        where known and unknown regions are repeatedly re-noised and denoised to
        eliminate boundary seams.

        Parameters
        ----------
        image : np.ndarray
            Original ground truth image/features of shape (N, D).
        mask : np.ndarray
            Binary mask of shape (N, D), 1 for known/observed pixels, 0 for missing.
        n_resample : int
            Number of RePaint harmonization iterations per reverse step.
        jump_length : int
            Number of forward re-noise steps during resampling jumps (default 1).
        """
        rng = _resolve_rng(random_state)
        image = np.atleast_2d(np.asarray(image, dtype=np.float64))
        mask = np.atleast_2d(np.asarray(mask, dtype=np.float64))
        N, D = image.shape
        z = rng.normal(size=(N, D))
        trajectory = [z.copy()] if return_trajectory else None

        n_resample = max(1, int(n_resample))
        jump_length = max(1, int(jump_length))

        for t in range(self.diffusion_model.T, 0, -1):
            for u in range(n_resample):
                # 1. Forward diffuse the known region to level t-1
                if t > 1:
                    noise_known = rng.normal(size=(N, D))
                    sqrt_alpha_bar = self.schedule.sqrt_alphas_cumprod[t - 1]
                    sqrt_one_minus = self.schedule.sqrt_one_minus_alphas_cumprod[t - 1]
                    z_known = sqrt_alpha_bar * image + sqrt_one_minus * noise_known
                else:
                    z_known = image

                # 2. Reverse step from t to t-1 for unknown region
                alpha_t = self.schedule.alphas[t]
                beta_t = self.schedule.betas[t]
                sqrt_one_minus_alpha_bar = self.schedule.sqrt_one_minus_alphas_cumprod[t]

                t_vec = np.full(N, t)
                pred_noise, _ = self.diffusion_model.model.forward(z, t_vec)
                mean = (1.0 / np.sqrt(alpha_t)) * (
                    z - (beta_t / sqrt_one_minus_alpha_bar) * pred_noise
                )

                if t > 1:
                    sigma_t = np.sqrt(self.schedule.posterior_variance[t])
                    z_unknown = mean + sigma_t * rng.normal(size=(N, D))
                else:
                    z_unknown = mean

                # 3. Combine known and infilled regions
                z = mask * z_known + (1.0 - mask) * z_unknown

                # 4. RePaint forward re-noise step to harmonize boundary
                if u < n_resample - 1 and t > 1:
                    if jump_length == 1:
                        beta_step = self.schedule.betas[t]
                        z = (
                            np.sqrt(1.0 - beta_step) * z
                            + np.sqrt(beta_step) * rng.normal(size=(N, D))
                        )
                    else:
                        t_jump_end = min(self.diffusion_model.T, t - 1 + jump_length)
                        for s in range(t, t_jump_end + 1):
                            b_s = self.schedule.betas[s]
                            z = np.sqrt(1.0 - b_s) * z + np.sqrt(b_s) * rng.normal(size=(N, D))
                        # Denoise back down to t
                        for s in range(t_jump_end, t, -1):
                            a_s = self.schedule.alphas[s]
                            b_s = self.schedule.betas[s]
                            s1m_s = self.schedule.sqrt_one_minus_alphas_cumprod[s]
                            pn, _ = self.diffusion_model.model.forward(z, np.full(N, s))
                            m_s = (1.0 / np.sqrt(a_s)) * (z - (b_s / s1m_s) * pn)
                            sig_s = np.sqrt(self.schedule.posterior_variance[s])
                            z = m_s + sig_s * rng.normal(size=(N, D))

            if trajectory is not None:
                trajectory.append(z.copy())

        if trajectory is not None:
            return z, np.array(trajectory)
        return z


# =====================================================================
# Classifier-Free Guidance (CFG)
# =====================================================================

class ClassifierFreeGuidedModel:
    r"""Classifier-Free Guided Diffusion Model (Ho & Salimans 2021).

    Trains a single model :math:`\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, y)` with null condition :math:`\emptyset`:

    .. math::
        \tilde{\boldsymbol{\epsilon}}(\mathbf{z}_t, t, y) = \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \emptyset) + \gamma \left( \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, y) - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \emptyset) \right) \tag{20.36}
    """

    def __init__(
        self,
        data_dim: int,
        num_classes: int,
        T: int = 100,
        hidden_dim: int = 128,
        p_uncond: float = 0.2,
        random_state: int = 42,
        schedule: NoiseSchedule | None = None,
    ):
        self.data_dim = data_dim
        self.num_classes = num_classes
        self.T = T
        self.hidden_dim = hidden_dim
        self.p_uncond = p_uncond
        self.schedule = (
            schedule
            if schedule is not None
            else LinearNoiseSchedule(T=T, beta_min=1e-4, beta_max=0.02)
        )

        rng = _resolve_rng(random_state)
        self.class_embed_dim = 16
        self.class_embeddings = rng.normal(
            0.0, 0.2, size=(num_classes + 1, self.class_embed_dim)
        )

        # Backbone MLP: [z, time_emb, class_emb] -> predicted noise
        self.time_embed_dim = 32
        total_in = data_dim + self.time_embed_dim + self.class_embed_dim

        self.W1 = rng.normal(0.0, np.sqrt(2.0 / total_in), size=(total_in, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, data_dim))
        self.b3 = np.zeros(data_dim, dtype=np.float64)

        self.m = [np.zeros_like(p) for p in self.parameters()]
        self.v = [np.zeros_like(p) for p in self.parameters()]
        self.step_count = 0

    def parameters(self) -> list[np.ndarray]:
        return [
            self.W1,
            self.b1,
            self.W2,
            self.b2,
            self.W3,
            self.b3,
            self.class_embeddings,
        ]

    def forward(
        self,
        z: np.ndarray,
        t: np.ndarray | int,
        y: np.ndarray | int,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward pass predicting noise conditioned on timestep t and class label y."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        N = z.shape[0]
        if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
            t_arr = np.full(N, int(t))
        else:
            t_arr = np.asarray(t)

        if np.isscalar(y) or (isinstance(y, np.ndarray) and y.ndim == 0):
            y_arr = np.full(N, int(y), dtype=np.int64)
        else:
            y_arr = np.asarray(y, dtype=np.int64)

        t_emb = sinusoidal_time_embedding(t_arr, self.time_embed_dim)
        c_emb = self.class_embeddings[y_arr]

        h0 = np.concatenate([z, t_emb, c_emb], axis=-1)
        a1 = h0 @ self.W1 + self.b1
        h1, sig1 = _silu(a1)

        a2 = h1 @ self.W2 + self.b2
        h2, sig2 = _silu(a2)

        out = h2 @ self.W3 + self.b3
        cache = {
            "h0": h0,
            "a1": a1,
            "h1": h1,
            "sig1": sig1,
            "a2": a2,
            "h2": h2,
            "sig2": sig2,
            "out": out,
            "y": y_arr,
            "t": t_arr,
        }
        return out, cache

    def backward(
        self,
        grad_out: np.ndarray,
        cache: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        """Compute analytical gradients w.r.t. all 7 parameter arrays (including class_embeddings)."""
        N = grad_out.shape[0]
        h2 = cache["h2"]
        a2 = cache["a2"]
        sig2 = cache["sig2"]
        h1 = cache["h1"]
        a1 = cache["a1"]
        sig1 = cache["sig1"]
        h0 = cache["h0"]
        y = cache["y"]

        dW3 = (h2.T @ grad_out) / N
        db3 = np.mean(grad_out, axis=0)

        dh2 = grad_out @ self.W3.T
        da2 = dh2 * _silu_grad(a2, sig2)
        dW2 = (h1.T @ da2) / N
        db2 = np.mean(da2, axis=0)

        dh1 = da2 @ self.W2.T
        da1 = dh1 * _silu_grad(a1, sig1)
        dW1 = (h0.T @ da1) / N
        db1 = np.mean(da1, axis=0)

        dh0 = da1 @ self.W1.T
        dc_emb = dh0[:, self.data_dim + self.time_embed_dim :]
        d_class_embeddings = np.zeros_like(self.class_embeddings)
        np.add.at(d_class_embeddings, y, dc_emb / N)

        return [dW1, db1, dW2, db2, dW3, db3, d_class_embeddings]

    def compute_training_loss(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray | None = None,
        noise: np.ndarray | None = None,
        drop_mask: np.ndarray | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[float, list[np.ndarray]]:
        """Compute CFG denoising MSE loss and analytical gradients (with null dropout)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        y_eff = np.asarray(y, dtype=np.int64).copy()
        N = x.shape[0]
        rng = _resolve_rng(random_state)

        if t is None:
            t = rng.integers(1, self.T + 1, size=N)
        if noise is None:
            noise = rng.normal(size=(N, self.data_dim))
        if drop_mask is None:
            drop_mask = rng.random(N) < self.p_uncond

        y_eff[drop_mask] = self.num_classes  # null token

        sqrt_alpha_bar = self.schedule.sqrt_alphas_cumprod[t, None]
        sqrt_one_minus = self.schedule.sqrt_one_minus_alphas_cumprod[t, None]
        z_t = sqrt_alpha_bar * x + sqrt_one_minus * noise

        pred_noise, cache = self.forward(z_t, t, y_eff)
        diff = pred_noise - noise
        loss = float(np.mean(np.sum(diff ** 2, axis=-1)))
        grad_out = 2.0 * diff
        grads = self.backward(grad_out, cache)
        return loss, grads

    def update_adam(
        self,
        grads: list[np.ndarray],
        lr: float = 2e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Update all parameters (including class embeddings) with Adam."""
        self.step_count += 1
        params = self.parameters()
        for i in range(len(params)):
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grads[i]
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1.0 - beta1 ** self.step_count)
            v_hat = self.v[i] / (1.0 - beta2 ** self.step_count)
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def train_step(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lr: float = 2e-3,
        random_state: int | np.random.Generator | None = None,
    ) -> float:
        """Execute one Adam optimization step on (x, y)."""
        loss, grads = self.compute_training_loss(x, y, random_state=random_state)
        self.update_adam(grads, lr=lr)
        return loss

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 3e-3,
        random_state: int | np.random.Generator | None = 42,
    ) -> list[float]:
        """Train Classifier-Free Guided diffusion model over multiple epochs."""
        rng = _resolve_rng(random_state)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        N = X.shape[0]
        loss_history: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(N)
            epoch_losses = []
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                loss = self.train_step(X[idx], y[idx], lr=lr, random_state=rng)
                epoch_losses.append(loss)
            loss_history.append(float(np.mean(epoch_losses)))

        return loss_history

    def predict_guided_noise(
        self,
        z: np.ndarray,
        t: np.ndarray | int,
        target_class: int,
        gamma: float = 2.0,
        negative_class: int | None = None,
    ) -> np.ndarray:
        r"""Compute guided noise prediction via Eq. (20.36)/(20.37) or Negative Prompting."""
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        N = z.shape[0]
        t_vec = np.full(N, int(t)) if np.isscalar(t) else np.asarray(t)
        y_cond = np.full(N, int(target_class), dtype=np.int64)
        y_base = np.full(
            N,
            self.num_classes if negative_class is None else int(negative_class),
            dtype=np.int64,
        )

        eps_cond, _ = self.forward(z, t_vec, y_cond)
        eps_base, _ = self.forward(z, t_vec, y_base)
        return eps_base + gamma * (eps_cond - eps_base)

    def sample_guided(
        self,
        num_samples: int,
        target_class: int,
        gamma: float = 2.0,
        guidance_interval: tuple[int, int] | None = None,
        negative_class: int | None = None,
        return_trajectory: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Sample using Classifier-Free Guidance (Eq. 20.36) with optional Guidance Interval & Negative Prompting."""
        rng = _resolve_rng(random_state)
        z = rng.normal(size=(num_samples, self.data_dim))
        trajectory = [z.copy()] if return_trajectory else None

        for t in range(self.T, 0, -1):
            alpha_t = self.schedule.alphas[t]
            beta_t = self.schedule.betas[t]
            sqrt_one_minus_alpha_bar = self.schedule.sqrt_one_minus_alphas_cumprod[t]

            active_gamma = gamma
            if guidance_interval is not None:
                t_min, t_max = guidance_interval
                if not (t_min <= t <= t_max):
                    active_gamma = 1.0

            guided_eps = self.predict_guided_noise(
                z,
                t,
                target_class=target_class,
                gamma=active_gamma,
                negative_class=negative_class,
            )
            mean = (1.0 / np.sqrt(alpha_t)) * (
                z - (beta_t / sqrt_one_minus_alpha_bar) * guided_eps
            )

            if t > 1:
                sigma_t = np.sqrt(self.schedule.posterior_variance[t])
                z = mean + sigma_t * rng.normal(size=z.shape)
            else:
                z = mean

            if trajectory is not None:
                trajectory.append(z.copy())

        if trajectory is not None:
            return z, np.array(trajectory)
        return z


# =====================================================================
# Simulation-Driven Figure Generation (Figures 20.8, 20.9)
# =====================================================================

def _train_default_patch_diffusion(random_state: int = 42) -> tuple[DiffusionModel, np.ndarray]:
    """Train a compact 8x8 structured-patch diffusion model for real inpainting demos."""
    X_patches, y_patches = make_structured_patch_dataset(n_samples=480, size=8, random_state=random_state)
    schedule = LinearNoiseSchedule(T=40, beta_min=1e-3, beta_max=0.12)
    mlp = TimeConditionedMLP(input_dim=64, hidden_dim=128, time_embed_dim=16, random_state=random_state)
    diff = DiffusionModel(data_dim=64, T=40, schedule=schedule, model=mlp, random_state=random_state)
    diff.fit(X_patches, epochs=45, batch_size=64, lr=4e-3, random_state=random_state)
    # Return a clean ring sample (class 1) for crisp visual boundary comparison
    ring_idx = int(np.where(y_patches == 1)[0][0])
    return diff, X_patches[ring_idx : ring_idx + 1]


def _boundary_tv_gap(img_2d: np.ndarray, mask_2d: np.ndarray) -> float:
    """Compute mean absolute intensity jump across the mask boundary."""
    diffs = []
    H, W = img_2d.shape
    for r in range(H):
        for c in range(W):
            if r + 1 < H and mask_2d[r, c] != mask_2d[r + 1, c]:
                diffs.append(abs(img_2d[r, c] - img_2d[r + 1, c]))
            if c + 1 < W and mask_2d[r, c] != mask_2d[r, c + 1]:
                diffs.append(abs(img_2d[r, c] - img_2d[r, c + 1]))
    return float(np.mean(diffs)) if diffs else 0.0


def generate_figure_20_8(
    save_path: str | None = None,
    diffusion_model: DiffusionModel | None = None,
    sample_patch: np.ndarray | None = None,
) -> plt.Figure:
    r"""Generate Figure 20.8: Diffusion Image Inpainting & RePaint Harmonization.

    Trained on 8x8 continuous structured patches (no pre-rendered PNGs).
    Compares Naive 1-Step Inpainting vs. RePaint Resampling Harmonization.
    """
    if diffusion_model is None or sample_patch is None:
        diffusion_model, sample_patch = _train_default_patch_diffusion(random_state=42)

    guided = ClassifierGuidedDiffusion(diffusion_model, lambda z, t, y: np.zeros(len(z)))

    mask_2d = np.ones((8, 8), dtype=np.float64)
    mask_2d[2:6, 2:6] = 0.0  # center 4x4 occluded
    mask_flat = mask_2d.reshape(1, 64)

    naive_out = guided.inpaint(sample_patch, mask_flat, n_resample=1, random_state=7)
    repaint_out, repaint_traj = guided.inpaint(
        sample_patch, mask_flat, n_resample=4, jump_length=1, return_trajectory=True, random_state=7
    )

    orig_2d = sample_patch.reshape(8, 8)
    masked_display = orig_2d.copy()
    masked_display[mask_2d == 0] = np.nan
    naive_2d = naive_out.reshape(8, 8)
    repaint_2d = repaint_out.reshape(8, 8)

    missing_mask = mask_2d == 0
    mse_naive = float(np.mean((naive_2d[missing_mask] - orig_2d[missing_mask]) ** 2))
    mse_repaint = float(np.mean((repaint_2d[missing_mask] - orig_2d[missing_mask]) ** 2))
    tv_orig = _boundary_tv_gap(orig_2d, mask_2d)
    tv_naive = _boundary_tv_gap(naive_2d, mask_2d)
    tv_repaint = _boundary_tv_gap(repaint_2d, mask_2d)

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#d63031", alpha=0.35)

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), dpi=300, layout="constrained")
    fig.suptitle(
        "Figure 20.8: Diffusion Inpainting & RePaint Boundary Harmonization (8x8 Trained Model)",
        fontsize=12.5,
        fontweight="bold",
    )

    top_items = [
        (orig_2d, "Original Ground Truth", "viridis"),
        (masked_display, "Masked Input (4x4 Missing)", cmap),
        (naive_2d, f"Naive Inpainting (1-step)\nMissing MSE = {mse_naive:.3f}", "viridis"),
        (repaint_2d, f"RePaint Harmonized (U=4)\nMissing MSE = {mse_repaint:.3f}", "viridis"),
    ]
    for ax, (arr, title, cm) in zip(axes[0], top_items):
        ax.imshow(arr, cmap=cm, vmin=-1.0, vmax=1.0, interpolation="nearest")
        # Draw dashed red border around occluded region
        rect = plt.Rectangle((1.5, 1.5), 4.0, 4.0, fill=False, edgecolor="#e17055", lw=1.6, ls="--")
        ax.add_patch(rect)
        ax.set_title(title, fontsize=10, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom row: 3 trajectory snapshots + 1 quantitative comparison bar chart
    T = diffusion_model.T
    snap_indices = [0, max(1, T // 2), max(1, int(0.8 * T))]
    snap_labels = [f"Reverse Step t={T}", f"Reverse Step t={T - snap_indices[1]}", f"Reverse Step t={T - snap_indices[2]}"]
    for idx_ax, (s_idx, lbl) in enumerate(zip(snap_indices, snap_labels)):
        ax = axes[1, idx_ax]
        ax.imshow(repaint_traj[s_idx, 0].reshape(8, 8), cmap="viridis", vmin=-1.2, vmax=1.2, interpolation="nearest")
        rect = plt.Rectangle((1.5, 1.5), 4.0, 4.0, fill=False, edgecolor="#74b9ff", lw=1.4, ls="--")
        ax.add_patch(rect)
        ax.set_title(lbl, fontsize=10, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    ax_bar = axes[1, 3]
    metrics = ["Missing MSE", "Boundary TV Gap"]
    x_pos = np.arange(len(metrics))
    w = 0.34
    ax_bar.bar(x_pos - w / 2, [mse_naive, tv_naive], width=w, label="Naive (U=1)", color="#e17055", alpha=0.88)
    ax_bar.bar(x_pos + w / 2, [mse_repaint, tv_repaint], width=w, label="RePaint (U=4)", color="#0984e3", alpha=0.88)
    ax_bar.axhline(tv_orig, color="#2d3436", ls=":", lw=1.2, label=f"True TV ({tv_orig:.2f})")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(metrics, fontsize=9)
    ax_bar.set_ylabel("Error / Discontinuity", fontsize=9)
    ax_bar.set_ylim(0.0, max(mse_naive, mse_repaint, tv_naive, tv_repaint, tv_orig) * 1.38)
    ax_bar.set_title("Quantitative Infill Quality", fontsize=10, pad=6)
    ax_bar.legend(fontsize=8, loc="upper left", frameon=True)
    ax_bar.grid(axis="y", alpha=0.3, ls="--")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def _train_default_cfg_2d(
    random_state: int = 42,
) -> tuple[ClassifierFreeGuidedModel, np.ndarray, np.ndarray, np.ndarray]:
    """Train a 2D 3-class ClassifierFreeGuidedModel for real CFG demonstrations."""
    X, y, centers = make_2d_multimodal_dataset(n_per_class=220, random_state=random_state)
    cfg = ClassifierFreeGuidedModel(
        data_dim=2, num_classes=3, T=50, hidden_dim=96, p_uncond=0.2, random_state=random_state
    )
    cfg.fit(X, y, epochs=90, batch_size=64, lr=4e-3, random_state=random_state)
    return cfg, X, y, centers


def generate_figure_20_9(
    save_path: str | None = None,
    cfg_model: ClassifierFreeGuidedModel | None = None,
    centers: np.ndarray | None = None,
) -> plt.Figure:
    r"""Generate Figure 20.9: Classifier-Free Guidance Sharpening & Fidelity-Diversity Trade-off.

    Uses a real trained ClassifierFreeGuidedModel on a 3-class 2D mixture (no pre-rendered PNGs).
    """
    if cfg_model is None or centers is None:
        cfg_model, _, _, centers = _train_default_cfg_2d(random_state=42)

    target_class = 2  # top mode at (0.0, 1.45)
    target_center = centers[target_class]

    # Sample across guidance scales
    gammas_curve = [0.0, 1.0, 3.0, 6.0]
    samples_by_gamma: dict[float, np.ndarray] = {}
    for g in gammas_curve:
        samples_by_gamma[g] = cfg_model.sample_guided(
            num_samples=240, target_class=target_class, gamma=g, random_state=100 + int(g * 10)
        )

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=300, layout="constrained")
    fig.suptitle(
        r"Figure 20.9: Classifier-Free Guidance ($\gamma$) — Density Sharpening & Fidelity–Diversity Trade-off",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel (a): 1D marginal KDE along y-axis (z_2) showing mode concentration
    ax_a = axes[0]
    grid_y = np.linspace(-2.5, 3.0, 300)
    styles = {
        0.0: ("#636e72", "--", r"$\gamma = 0.0$ (Unconditional)"),
        1.0: ("#0984e3", "-", r"$\gamma = 1.0$ (Conditional)"),
        3.0: ("#d63031", "-", r"$\gamma = 3.0$ (Guided)"),
        6.0: ("#6c5ce7", "-.", r"$\gamma = 6.0$ (Strong CFG)"),
    }
    for g in gammas_curve:
        vals = samples_by_gamma[g][:, 1]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 5 and np.std(vals) > 1e-4:
            kde = gaussian_kde(vals)
            dens = kde(grid_y)
        else:
            dens = norm.pdf(grid_y, float(np.mean(vals)), max(float(np.std(vals)), 0.1))
        col, ls, lbl = styles[g]
        ax_a.plot(grid_y, dens, color=col, ls=ls, lw=2.0, label=lbl)
    ax_a.axvline(target_center[1], color="#2d3436", ls=":", lw=1.2, label="Target Mode $z_2$")
    ax_a.set_title("(a) 1D Marginal Density Sharpening", fontsize=10.5, pad=6)
    ax_a.set_xlabel(r"Latent coordinate $z_2$", fontsize=9.5)
    ax_a.set_ylabel("Estimated Density", fontsize=9.5)
    ax_a.legend(fontsize=8, loc="upper left", frameon=True)
    ax_a.grid(True, alpha=0.3, ls="--")

    # Panel (b): 2D samples (gamma=1 vs gamma=3) + CFG extrapolated vector field at mid-t
    ax_b = axes[1]
    s1 = samples_by_gamma[1.0]
    s3 = samples_by_gamma[3.0]
    ax_b.scatter(s1[:, 0], s1[:, 1], s=14, alpha=0.42, color="#0984e3", label=r"$\gamma=1.0$ samples")
    ax_b.scatter(s3[:, 0], s3[:, 1], s=16, alpha=0.55, color="#d63031", label=r"$\gamma=3.0$ samples")
    ax_b.scatter(centers[:, 0], centers[:, 1], marker="*", s=160, color="#fdcb6e", edgecolor="#2d3436", zorder=5, label="Data Modes")

    gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 9), np.linspace(-1.8, 2.4, 9))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    t_mid = max(2, cfg_model.T // 3)
    guided_eps = cfg_model.predict_guided_noise(grid_pts, t=t_mid, target_class=target_class, gamma=3.0)
    # Score direction points opposite to predicted noise: s ~ -eps
    u = -guided_eps[:, 0].reshape(gx.shape)
    v = -guided_eps[:, 1].reshape(gx.shape)
    ax_b.quiver(gx, gy, u, v, color="#2d3436", alpha=0.45, scale=48.0, width=0.004)
    ax_b.set_xlim(-2.4, 2.4)
    ax_b.set_ylim(-2.0, 2.6)
    ax_b.set_title("(b) 2D CFG Score Field & Samples", fontsize=10.5, pad=6)
    ax_b.set_xlabel(r"$z_1$", fontsize=9.5)
    ax_b.set_ylabel(r"$z_2$", fontsize=9.5)
    ax_b.legend(fontsize=8, loc="lower left", frameon=True)
    ax_b.grid(True, alpha=0.3, ls="--")

    # Panel (c): Fidelity vs Diversity Pareto curve across gamma sweep + Guidance Interval
    ax_c = axes[2]
    sweep_gammas = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    fidelities = []
    diversities = []
    # Continuous fidelity: average Gaussian mode affinity exp(-||z - mu_target||^2 / (2 * 0.45^2))
    sigma_mode = 0.45
    for g in sweep_gammas:
        pts = cfg_model.sample_guided(num_samples=220, target_class=target_class, gamma=g, random_state=202)
        sq_dist = np.sum((pts - target_center[None, :]) ** 2, axis=-1)
        fidelity = float(np.mean(np.exp(-sq_dist / (2.0 * sigma_mode ** 2))))
        diversity = float(np.sqrt(np.mean(np.var(pts, axis=0))))
        fidelities.append(fidelity)
        diversities.append(diversity)

    ax_c.plot(diversities, fidelities, "-o", color="#0984e3", lw=2.0, ms=6, label="Standard CFG Sweep")
    offsets = {
        0.0: (-28, 8),
        0.5: (6, 4),
        1.0: (7, 4),
        2.0: (8, -6),
        3.0: (-36, -4),
        5.0: (7, 4),
    }
    for g, div_val, fid_val in zip(sweep_gammas, diversities, fidelities):
        ax_c.annotate(
            f"$\\gamma={g:g}$",
            (div_val, fid_val),
            textcoords="offset points",
            xytext=offsets[g],
            fontsize=8,
            color="#2d3436",
        )

    # Guidance Interval (Kynkäänniemi et al., 2024): apply gamma=5 only on mid noise interval
    t_low, t_high = int(0.2 * cfg_model.T), int(0.75 * cfg_model.T)
    gi_pts = cfg_model.sample_guided(
        num_samples=220,
        target_class=target_class,
        gamma=5.0,
        guidance_interval=(t_low, t_high),
        random_state=202,
    )
    gi_sq_dist = np.sum((gi_pts - target_center[None, :]) ** 2, axis=-1)
    gi_fid = float(np.mean(np.exp(-gi_sq_dist / (2.0 * sigma_mode ** 2))))
    gi_div = float(np.sqrt(np.mean(np.var(gi_pts, axis=0))))
    ax_c.scatter([gi_div], [gi_fid], marker="D", s=85, color="#00b894", edgecolor="#2d3436", zorder=6,
                 label="Guidance Interval ($\\gamma=5$)")

    ax_c.set_title("(c) Fidelity vs. Diversity Trade-off", fontsize=10.5, pad=6)
    ax_c.set_xlabel("Diversity (RMS Sample Std)", fontsize=9.5)
    ax_c.set_ylabel("Fidelity (Target Mode Affinity)", fontsize=9.5)
    ax_c.set_xlim(min(diversities) - 0.12, max(diversities) + 0.12)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.legend(fontsize=8, loc="lower left", frameon=True)
    ax_c.grid(True, alpha=0.3, ls="--")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def generate_all_section_20_4_figures() -> dict[str, plt.Figure]:
    r"""Generate and save all Figure reproductions for Section 20.4 (Figures 20.8, 20.9)."""
    fig_map = {
        "fig_20_8.png": generate_figure_20_8,
        "fig_20_9.png": generate_figure_20_9,
    }
    canonical_names = {
        "fig_20_8.png": "fig20_8_diffusion_inpainting.png",
        "fig_20_9.png": "fig20_9_cfg_guidance_tradeoff.png",
    }

    results: dict[str, plt.Figure] = {}
    base_dir = os.path.dirname(os.path.dirname(__file__))
    ch_result_dir = os.path.join(base_dir, "20", "result")
    global_result_dir = os.path.join(base_dir, "result")
    os.makedirs(ch_result_dir, exist_ok=True)
    os.makedirs(global_result_dir, exist_ok=True)

    for filename, gen_fn in fig_map.items():
        ch_path = os.path.join(ch_result_dir, filename)
        global_path = os.path.join(global_result_dir, filename)
        capitalized_filename = filename.replace("fig_", "Figure_")
        ch_cap_path = os.path.join(ch_result_dir, capitalized_filename)
        global_cap_path = os.path.join(global_result_dir, capitalized_filename)
        ch_canon_path = os.path.join(ch_result_dir, canonical_names[filename])

        fig = gen_fn(ch_path)
        fig.savefig(global_path, dpi=300, bbox_inches="tight")
        fig.savefig(ch_cap_path, dpi=300, bbox_inches="tight")
        fig.savefig(global_cap_path, dpi=300, bbox_inches="tight")
        fig.savefig(ch_canon_path, dpi=300, bbox_inches="tight")
        results[filename] = fig

    return results
