"""``q_credit_probe.py``'s estimators and statistics: the credits'
identities, Q-Prop's analytic term, the unbiased U-statistics and the
capacity heads (CPU; the probe itself runs on CUDA through mlq)."""

from __future__ import annotations

import math

import pytest
import torch

from postraining.latent_jepa.maxrl import maxrl_coefficients
from postraining.latent_jepa.q_credit_probe import (CREDITS, credit_coefficients, fit_capacity, gram_matrix,
                                                    jackknife, next_values, qprop_analytic, summary, u_statistics)
from postraining.tests.test_latent_jepa_rl import gen

G = torch.tensor([1.0, 0, 0.5, 0.25, 0.75, 0, 0, 0.1])
VALID = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]] * 2, dtype=torch.bool)


def test_next_value_is_the_next_columns_and_the_return_after_the_last_action():
    c = torch.arange(32.0).view(8, 4)
    nxt = next_values(c, VALID, G)
    assert nxt[0, 0] == c[0, 1] and nxt[0, 1] == c[0, 2] and nxt[0, 2] == G[0]
    assert nxt[1, 1] == G[1] and nxt[2, 3] == G[2] and nxt[3, 0] == G[3]


def test_credit_identities():
    mx = maxrl_coefficients(G.double(), 4)
    w, m = (4 * mx.decoder).float(), mx.level.float()
    c = torch.rand(8, 4, generator=gen(1))
    q = c + 0.1 * torch.randn(8, 4, generator=gen(2))
    coefs = credit_coefficients(G, m, w, c, q, VALID, torch.zeros(8, 4))
    assert set(coefs) == set(CREDITS)
    torch.testing.assert_close(coefs["return"], (4 * mx.actor).float()[:, None].expand(8, 4), rtol=0, atol=1e-6)
    # The requested credit is the return's at Q = G, and its parts add up.
    at_g = credit_coefficients(G, m, w, c, G[:, None].expand(8, 4), VALID, torch.zeros(8, 4))
    torch.testing.assert_close(at_g["action_value"], at_g["return"])
    torch.testing.assert_close(coefs["action_value"], coefs["action_advantage"] + w[:, None] * (c - m[:, None]))
    torch.testing.assert_close(coefs["qprop"] + coefs["action_value"], coefs["return"])
    # The TD credits telescope along a row: sum_t (c_{t+1} - c_t) = G - c_0.
    td = (coefs["value_td"] * VALID).sum(1) / w
    torch.testing.assert_close(td, G - c[:, 0], rtol=0, atol=1e-5)


def test_qprop_analytic_gradient_is_the_critics_action_gradient():
    w = torch.tensor([2.0, 0.5])
    u, sigma = torch.randn(2, 3, 4, generator=gen(3)), torch.rand(2, 3, 4, generator=gen(4)) + 0.1
    mu = torch.randn(2, 3, 4, generator=gen(5), requires_grad=True)
    qprop_analytic(w, u, sigma, mu).sum().backward()
    torch.testing.assert_close(mu.grad, w[:, None, None] * u / sigma)


def test_u_statistics_are_unbiased_for_the_mean_gradients_inner_products():
    """g_k = mean + noise with noise far above the mean: the plain average of
    |g_k|^2 overstates |E g|^2 by the noise power, the U-statistic does not."""
    k, p = 400, 50
    mean = torch.zeros(3, p, dtype=torch.float64)
    mean[0, 0], mean[1, 0], mean[2, 1] = 1.0, 0.5, 1.0  # cos(0, 1) = 1, cos(0, 2) = 0
    noise = 3.0 * torch.randn(k, 3, p, generator=gen(6), dtype=torch.float64)
    gram = gram_matrix(mean + noise, chunk=7)
    flat = (mean + noise).reshape(k * 3, p)
    torch.testing.assert_close(gram.reshape(k * 3, k * 3), flat @ flat.T)
    dot, second = u_statistics(gram)
    out = jackknife(gram, ("a", "b", "c"))
    assert abs(float(dot[0, 0]) - 1) < 4 * out["a"]["mean_sq_se"] and float(second[0, 0]) > 400
    assert abs(out["b"]["cos_ref"] - 1) < 4 * out["b"]["cos_ref_se"]
    assert abs(out["b"]["ascent_ref"] - 0.5) < 4 * out["b"]["ascent_ref_se"]
    assert abs(out["c"]["ascent_ref"]) < 4 * out["c"]["ascent_ref_se"]


def test_summary_of_noise_free_gradients():
    g = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]] * 3, dtype=torch.float64)
    out = summary(*u_statistics(gram_matrix(g)), ("r", "x", "y"))
    assert out["x"]["cos_ref"] == pytest.approx(1) and out["x"]["ascent_ref"] == pytest.approx(2)
    assert out["y"]["cos_ref"] == pytest.approx(0) and out["r"]["snr"] == math.inf


@pytest.mark.parametrize("signal", [True, False])
def test_capacity_heads_find_an_action_signal_only_when_there_is_one(signal):
    n, prompts = 12000, 600
    h = torch.randn(n, 8, generator=gen(7))
    eps = torch.randn(n, 4, generator=gen(8))
    prompt = torch.arange(n) % prompts
    g = 0.3 * h[:, 0] + (0.5 * eps[:, 0] * h[:, 1] if signal else 0) + 0.3 * torch.randn(n, generator=gen(9))
    out = fit_capacity(h, eps, g, prompt, seed=0, hidden=32, steps=3000, batch=1024, lr=3e-3)
    assert out["actions"]["test"] > 0 and out["prompts"]["test"] == 120
    if signal:
        assert out["action_r2_linear"] > 0.3 and out["action_r2_mlp"] > 0.3
    else:
        assert out["action_r2_linear"] < 0.02 and out["action_r2_mlp"] < 0.02
