"""TL1's replay maps."""

from __future__ import annotations

import torch

from postraining.latent_jepa.tl1_probe import permuted, replay_map


def test_blend_zero_is_the_row_and_blend_one_is_fresh():
    y = torch.ones(2, 3, 2)
    mu, scale, eps = torch.zeros(2, 2), torch.ones(2, 2), torch.full((2, 2), 5.0)
    assert (replay_map(y)("thought", mu, scale, eps) == 1).all()
    assert (replay_map(y, blend=1.0)("thought", mu, scale, eps) == 5).all()


def test_blend_keeps_unit_variance():
    torch.manual_seed(0)
    y, eps = torch.randn(1, 1, 200000), torch.randn(1, 200000)
    out = replay_map(y, blend=0.6)("thought", torch.zeros(1, 200000), torch.ones(1, 200000), eps)
    assert abs(out.var().item() - 1) < .02


def test_prefix_keeps_only_the_first_slots_and_answers_their_own_noise():
    y = torch.ones(1, 3, 1)
    mu, scale, eps = torch.zeros(1, 1), torch.ones(1, 1), torch.full((1, 1), 5.0)
    noise = replay_map(y, prefix=1)
    assert noise("thought", mu, scale, eps).item() == 1 and noise("thought", mu, scale, eps).item() == 5
    assert noise("answer", mu, scale, eps).item() == 5


def test_permuted_shuffles_within_each_prompt():
    w = torch.arange(40.0).view(2, 20)
    out = permuted(w, torch.Generator().manual_seed(0))
    assert (out.sort(1).values == w).all() and (out != w).any()
