"""The estimator-variance diagnostic's statistics on synthetic gradients."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa.estimator_variance import Moments, parse_args


def test_moments_recover_the_signal_to_noise_of_a_known_estimator():
    torch.manual_seed(0)
    mean, noise, n = torch.zeros(1000), 3.0, 4000
    mean[0] = 1.0  # |E g|^2 = 1, tr Var = 1000 * 9
    clean, noisy = Moments(), Moments()
    for i in range(n):
        eps = torch.randn(1000)
        clean.add(mean + 0.1 * eps, i % 2)
        noisy.add(mean + noise * eps, i % 2)
    reference = clean.means()
    a, b = clean.summary(reference), noisy.summary(reference)
    assert a["snr"] == pytest.approx(1 / (1000 * 0.01), rel=0.1)
    assert b["snr"] == pytest.approx(1 / (1000 * 9), rel=0.5)
    assert a["split_cos"] > 0.95 and b["split_cos"] < a["split_cos"]
    assert a["ref_cos"] > 0.95 and 0 < b["ref_cos"] < a["ref_cos"]


def test_the_diagnostic_needs_two_halves():
    base = ["--run-dir", "r", "--pretrain", "p", "--critic", "c"]
    assert parse_args(base + ["--batches", "8"]).batches == 8
    with pytest.raises(SystemExit):
        parse_args(base + ["--batches", "7"])
