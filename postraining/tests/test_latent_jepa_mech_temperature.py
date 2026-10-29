"""``mech_temperature``: the content/temperature split on synthetic draws (CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from postraining.latent_jepa import mech_temperature as T


def draws(sampled, argmax, rewards=None):
    n = len(sampled)
    return pd.DataFrame({"draw": range(n), "answer": sampled, "mean_answer": argmax,
                         "reward": rewards if rewards is not None else [0.0] * n, "mean_reward": [0.0] * n})


def test_temperature_only_draws_have_no_content_share():
    p = np.full(4, 0.5)
    r = T.prompt_row(draws(["1", "2", "1", "3"], ["1"] * 4), p, "1")
    assert r["argmax_distinct"] == 1 and r["argmax_entropy"] == 0 and r["argmax_equals_det"] == 1
    assert r["sampled_differs_from_own_argmax"] == 0.5
    assert r["var_between"] == 0 and r["var_within"] == pytest.approx(0.25) and r["content_share"] == 0


def test_content_only_draws_have_full_content_share():
    p = np.array([1.0, 0.0, 1.0, 0.0])
    r = T.prompt_row(draws(["1", "2", "1", "2"], ["1", "2", "1", "2"]), p, "1")
    assert r["argmax_distinct"] == 2 and r["argmax_entropy"] == pytest.approx(np.log(2))
    assert r["argmax_equals_det"] == 0.5 and r["sampled_differs_from_own_argmax"] == 0
    assert r["var_within"] == 0 and r["content_share"] == 1
    # the law of total variance: within + between is the reward variance of a Bernoulli(p_s) mixture
    q = np.array([0.2, 0.9, 0.5, 0.5])
    r = T.prompt_row(draws(["1"] * 4, ["1"] * 4), q, "1")
    assert r["var_within"] + r["var_between"] == pytest.approx(q.mean() * (1 - q.mean()))
