"""FM4's slot restriction and corrected interval, on CPU."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa.thought_early_transfer import corrected, cross_fit_panel, early_energy_share, in_q_mid, in_range, independent_ratio, ratio_interval, same_module_share, spearman_brown, split_cosine


def test_in_range_keeps_only_the_slots_and_leaves_the_input():
    shift = torch.ones(2, 5, 3)
    out = in_range(shift, 1, 3)
    assert out[:, 1:3].eq(1).all() and out[:, 0].eq(0).all() and out[:, 3:].eq(0).all()
    assert shift.eq(1).all()


def test_correction_widens_the_interval_around_the_same_mean():
    data = np.random.default_rng(0).normal(.1, 1, 500)
    one, three = corrected(data, np.zeros(500), np.random.default_rng(1), 1), corrected(data, np.zeros(500), np.random.default_rng(1), 3)
    assert one[0] == three[0] and three[1] < one[1] and three[2] > one[2]



def test_split_cosine_and_reliability():
    table = torch.randn(4, 8)
    assert abs(split_cosine(table, table) - 1) < 1e-9
    assert spearman_brown(1.0) == 1.0 and spearman_brown(-.1) == 0.0
    assert abs(spearman_brown(.5) - 2 / 3) < 1e-9


def test_ratio_interval_covers_the_planted_ratio():
    rng = np.random.default_rng(0)
    bottom = rng.normal(1, .5, 2000)
    top = .5 * bottom + rng.normal(0, .1, 2000)
    value, low, high = ratio_interval(top, bottom, np.random.default_rng(1))
    assert low < .5 < high and abs(value - .5) < .02


def test_same_module_share_separates_clusters_and_mixed_states():
    torch.manual_seed(0)
    fit_labels = torch.arange(400) % 2
    direction = torch.eye(8)[0]
    h_fit = (2.0 * fit_labels[:, None, None] - 1) * direction + .05 * torch.randn(400, 1, 8)
    read_labels = torch.tensor([0, 1])
    h_read = (2.0 * read_labels[:, None, None] - 1) * direction
    assert same_module_share(h_read, h_fit, read_labels, fit_labels, k=32) == [1.0]
    assert abs(same_module_share(h_read, torch.randn(400, 1, 8), read_labels, fit_labels, k=32)[0] - .5) < .3


def test_early_energy_share():
    shift = torch.zeros(2, 4, 3)
    shift[0, 0, 0], shift[0, 2, 0] = 1, 1
    assert early_energy_share(shift, 1).tolist() == [.5, 0.0]


def test_bonferroni_widens_the_ratio_interval():
    rng = np.random.default_rng(0)
    bottom = rng.normal(1, 1, 500)
    top = rng.normal(.5, 1, 500)
    _, low, high = ratio_interval(top, bottom, np.random.default_rng(1))
    _, wide_low, wide_high = ratio_interval(top, bottom, np.random.default_rng(1), tests=3)
    assert wide_low < low and wide_high > high


def test_cross_fit_panel_reads_only_q_mid_prompts_of_the_left_out_fold():
    q = np.random.default_rng(0).uniform(0, 1, (40, 8)) * np.random.default_rng(1).integers(0, 2, (40, 8))
    panel = cross_fit_panel(q, 4, 16)
    for fold, chosen in enumerate(panel):
        assert len(chosen) == 16
        assert (chosen // 8 % 4 == fold).all()
        assert in_q_mid(q.reshape(-1)[chosen]).all()


def test_cross_fit_panel_refuses_a_short_fold():
    try:
        cross_fit_panel(np.zeros((8, 4)), 4, 1)
    except SystemExit:
        return
    raise AssertionError("an empty fold passed")


def test_independent_ratio_covers_the_planted_ratio():
    rng = np.random.default_rng(0)
    value, low, high = independent_ratio(rng.normal(.2, .5, 2000), rng.normal(1, .5, 3000), np.random.default_rng(1), tests=3)
    assert low < .2 < high and abs(value - .2) < .05


def test_cross_fit_panel_skips_the_first_chunks():
    q = np.full((40, 8), .5)
    assert all((chosen // 8 >= 12).all() for chosen in cross_fit_panel(q, 4, 16, skip=12))
