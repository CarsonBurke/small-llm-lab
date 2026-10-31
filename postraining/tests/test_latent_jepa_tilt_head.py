"""The tilt head's closed-form regression and its effect on the policy."""

from __future__ import annotations

import torch

from postraining.latent_jepa.tilt_head_probe import NormalEquations, TiltedMean
from postraining.tests.test_latent_jepa_rl import fixed_std, latent_model


def test_weighted_regression_recovers_a_weighted_linear_target():
    torch.manual_seed(0)
    x = torch.randn(4000, 3)
    truth = torch.tensor([[1.0, -2.0], [0.5, 0.0], [0.0, 3.0]])
    y = x @ truth + 0.7
    w = torch.rand(4000)
    eq = NormalEquations(3, 2, "cpu")
    for part in range(0, 4000, 1000):
        eq.add(x[part:part + 1000], y[part:part + 1000], w[part:part + 1000])
    beta = eq.solve(1e-9)
    assert torch.allclose(beta[:3].float(), truth, atol=1e-3)
    assert torch.allclose(beta[3].float(), torch.full((2,), 0.7), atol=1e-3)
    assert beta.dtype == torch.float64 and eq.solve(100.0)[:3].abs().sum() < beta[:3].abs().sum()


def test_gain_zero_is_the_head_and_gain_moves_by_sigma_f():
    model, _ = latent_model()
    model.eval()
    std = fixed_std(model)
    h = torch.randn(2, 3, model.cfg.dim)
    plain = model.mu_proj(h, None, False)
    beta = torch.zeros(model.cfg.dim + 1, model.cfg.latent_dim)
    beta[-1] = 1.0  # f(h) is one everywhere
    assert torch.equal(TiltedMean(model.mu_proj, std, beta, 0.0)(h), plain)
    moved = TiltedMean(model.mu_proj, std, beta, 2.0)(h) - plain
    assert torch.allclose(moved, 2.0 * std(h), atol=1e-5)
