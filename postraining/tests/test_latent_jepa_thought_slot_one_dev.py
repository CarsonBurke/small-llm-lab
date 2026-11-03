"""FM8's lookup matches FM7's readout, is safe on massless neighbours, and selects q_mid prompts in order, on CPU."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa.thought_slot_one_dev import nearest, nearest_mean, q_mid_rows
from postraining.latent_jepa.thought_slot_one_readout import row_neighbours


def test_nearest_mean_is_fm7s_readout():
    torch.manual_seed(0)
    bank, total, h, mass = torch.randn(500, 6), torch.randn(500, 3), torch.randn(4, 6), torch.rand(500)
    assert torch.allclose(nearest_mean(nearest(h, bank, 64), total, mass), row_neighbours(h, bank, total, mass), atol=1e-5)


def test_nearest_mean_is_zero_without_mass():
    out = nearest_mean(torch.tensor([[0, 1]]), torch.zeros(2, 3), torch.zeros(2))
    assert torch.equal(out, torch.zeros(1, 3))


def test_nearer_k_are_a_prefix_of_wider_k():
    torch.manual_seed(1)
    bank, h = torch.randn(300, 5), torch.randn(3, 5)
    assert torch.equal(nearest(h, bank, 8), nearest(h, bank, 256)[:, :8])


def test_q_mid_rows_takes_the_first_in_order():
    q = np.array([0.0, .5, 1.0, .02, .995, .3])
    assert q_mid_rows(q, 2).tolist() == [1, 3]
    assert q_mid_rows(q, 9).tolist() == [1, 3, 5]
