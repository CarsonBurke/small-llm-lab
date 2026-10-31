"""TL2's shifted thoughts."""

from __future__ import annotations

import torch

from postraining.latent_jepa.tl2_probe import ShiftedThoughts


def shifted(beta, gain, sampled):
    out = ShiftedThoughts(lambda h: torch.full_like(h[..., :1], 0.5), beta, gain, sampled)
    return out, out(torch.ones(2, 3))


def test_shift_is_gain_sigma_f_on_thoughts_only():
    beta = torch.zeros(4, 3)
    beta[3] = 1.0  # the intercept
    head, scale = shifted(beta, 2.0, True)
    mu, eps = torch.zeros(2, 3), torch.ones(2, 3)
    assert torch.allclose(head.noise("thought", mu, scale, eps), torch.full((2, 3), 1.5))
    assert torch.allclose(head.noise("answer", mu, scale, eps), torch.full((2, 3), 0.5))


def test_deterministic_drops_eps_everywhere_and_keeps_the_shift():
    beta = torch.zeros(4, 3)
    beta[3] = 1.0
    head, scale = shifted(beta, 2.0, False)
    mu, eps = torch.zeros(2, 3), torch.ones(2, 3)
    assert torch.allclose(head.noise("thought", mu, scale, eps), torch.ones(2, 3))
    assert (head.noise("answer", mu, scale, eps) == 0).all()


def test_no_head_is_the_plain_policy():
    head, scale = shifted(None, 2.0, True)
    mu, eps = torch.zeros(2, 3), torch.ones(2, 3)
    assert (head.noise("thought", mu, scale, eps) == 0.5).all()
