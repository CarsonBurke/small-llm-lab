"""FM3's estimators recover planted signal at noise far above it and read zero without it, on CPU."""

from __future__ import annotations

import torch

from postraining.latent_jepa.thought_signal_budget import (block_energy, cross_groups, kish_share, module_energy, module_table, neighbour_table,
                                                           normalized, positive_scale, second_moment_cross, slot_table, to_norm, weighted_sum)


def test_cross_groups_recovers_a_planted_prompt_signal_under_noise():
    torch.manual_seed(0)
    signal = torch.randn(2000, 1, 5, 16) * .1  # energy .01 per dim, 16 dims, 5 slots: .8 in total
    x = signal + torch.randn(2000, 8, 5, 16)
    assert abs(float(cross_groups(x, x).sum(-1).mean()) - .8) < .25
    assert abs(float(cross_groups(x - signal, x - signal).sum(-1).mean())) < .25


def test_cross_groups_is_the_direct_mean_of_ordered_pairs():
    x, z = torch.randn(3, 4, 2, 6), torch.randn(3, 4, 2, 6)
    direct = sum((x[:, i] * z[:, j]).sum(-1) for i in range(4) for j in range(4) if i != j) / 12
    assert torch.allclose(cross_groups(x, z), direct.double(), atol=1e-5)


def test_weighted_shift_normalizes_empties_and_keeps_tiny_coefficients():
    y = torch.ones(3, 2, 1, 3)
    a = torch.tensor([[1.0, 3.0], [0.0, 0.0], [1e-40, 3e-40]], dtype=torch.float64)
    out = normalized(weighted_sum(y, a), positive_scale(a))
    assert torch.allclose(out[0], torch.ones(1, 3).double())
    assert float(out[1].abs().sum()) == 0
    assert torch.allclose(out[2], torch.ones(1, 3).double())


def test_to_norm_scales_each_prompt_and_leaves_zero():
    shift = torch.stack([torch.ones(2, 3), torch.zeros(2, 3)])
    out = to_norm(shift, 8.0)
    assert abs(float(out[0].square().sum().sqrt()) - 8) < 1e-5
    assert float(out[1].abs().sum()) == 0


def test_block_energy_matches_pairs_and_its_error_covers_truth():
    m = torch.randn(40, 8).double()
    direct = sum((m[i] * m[j]).sum() for i in range(40) for j in range(40) if i != j) / (40 * 39)
    value, se = block_energy(m)
    assert abs(value - float(direct)) < 1e-9
    assert abs(value) < 4 * se and se > 0
    value, se = block_energy(m + .5)  # the shared mean: energy 8 * .25
    assert abs(value - 2) < 4 * se + .1


def test_module_energy_finds_means_that_cancel_overall():
    torch.manual_seed(1)
    labels = torch.tensor([0, 1]).repeat(40, 16)
    signal = (1.0 - 2.0 * labels[:, :, None, None]).double()
    total = torch.randn(40, 32, 1, 4).double() * .5 + signal
    mass = torch.ones(40, 32).double()
    assert abs(module_energy(total, mass, labels)[0] - 4) < .5
    assert abs(block_energy(total.mean(1))[0]) < .1


def test_tables_are_mass_weighted_means():
    total = torch.tensor([[[2.0]], [[9.0]]])
    mass = torch.tensor([1.0, 3.0])
    assert abs(float(slot_table(total, mass)) - 11 / 4) < 1e-6
    out = module_table(total, mass, torch.tensor([0, 1]), torch.tensor([1, 2]))
    assert abs(float(out[0]) - 3) < 1e-6 and float(out[1]) == 0


def test_neighbour_table_reads_a_state_predictable_shift_and_not_noise():
    torch.manual_seed(2)
    p = 3000
    h_fit, h_read = torch.randn(p, 2, 8), torch.randn(400, 2, 8)
    direction = torch.randn(8, 4) * .3
    noisy = h_fit @ direction + torch.randn(p, 2, 4)
    table = neighbour_table(h_read, h_fit, noisy, torch.ones(p), k=64)
    assert float((table * (h_read @ direction)).sum(-1).mean()) > .1
    empty = neighbour_table(h_read, h_fit, torch.randn(p, 2, 4), torch.ones(p), k=64)
    assert abs(float((empty * (h_read @ direction)).sum(-1).mean())) < .08


def test_second_moment_is_zero_for_the_behaviour_law_and_reads_a_planted_variance_tilt():
    torch.manual_seed(3)
    y = torch.randn(400, 8, 16, 2, 8)
    n = torch.full((400, 8, 16), 1 / 16.0)
    assert abs(float(second_moment_cross(y, n).mean())) < .2
    # Winners with half the amplitude in one coordinate: ||Sigma - I||_F^2 = (.25 - 1)^2.
    y[..., 0] *= .5
    assert abs(float(second_moment_cross(y, n).mean()) - .5625) < .25


def test_kish_share():
    assert abs(kish_share(torch.ones(10)) - 1) < 1e-9
    assert abs(kish_share(torch.tensor([1.0] + [0.0] * 9)) - .1) < 1e-9
