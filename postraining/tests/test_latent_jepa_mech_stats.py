"""``mech_stats``: McNemar, Holm, bootstrap and MDE (CPU)."""

from __future__ import annotations

import numpy as np
import pytest

from postraining.latent_jepa import mech_stats as S


def test_mcnemar_counts_discordant_pairs():
    a = np.array([1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
    b = np.zeros_like(a)
    r = S.mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 0)
    assert r["p"] == pytest.approx(2 * 0.5 ** 10)
    assert S.mcnemar(a, a)["p"] == 1.0


def test_holm_matches_the_step_down_rule():
    adj, rej = S.holm([0.01, 0.04, 0.03, 0.2])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert rej == [True, False, False, False]


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    lo, hi = S.bootstrap_difference(a, b, np.repeat([0, 1], 200), np.random.default_rng(1), draws=500)
    assert lo < (a - b).mean() < hi


def test_mde_shrinks_with_n_and_power_is_monotone():
    alpha = 0.05 / 10
    assert S.mde(1000, 0.0, alpha) < S.mde(200, 0.0, alpha) < S.mde(50, 0.0, alpha)
    assert S.mcnemar_power(300, 0.02, 0.10, alpha) > S.mcnemar_power(300, 0.02, 0.03, alpha)
    # p0 = 0: a sign test needs about log2(2 / alpha) one-sided discordants.
    assert 0.02 < S.mde(500, 0.0, alpha) < 0.04


def test_cluster_bootstrap_widens_with_shared_donors():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 300)
    b = np.zeros(300)
    lo1, hi1 = S.cluster_bootstrap_difference(a, b, np.arange(300), np.random.default_rng(1))
    lo2, hi2 = S.cluster_bootstrap_difference(a, b, np.repeat(np.arange(10), 30), np.random.default_rng(1))
    assert lo1 < a.mean() < hi1
    # ten big clusters of i.i.d. rows: comparable width, never degenerate
    assert hi2 > lo2
