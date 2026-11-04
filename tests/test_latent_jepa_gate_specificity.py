"""Deterministic saved-statistic/probability checks; no neural model execution."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
import analyze_latent_jepa_gate_specificity as audit


def row(gold, wrong, **other):
    return {"d_reach": gold, "d_reach_wrong": wrong, **other}


def test_joint_disjoint_outcome_bounds_identify_saturated_and_zero_baselines():
    bounds = audit.feasibility([row(1., -1.), row(0., 0.)])
    assert bounds == {"gold_lower": 0., "gold_upper": 0., "wrong_lower": 1.,
                      "wrong_upper": 1., "joint_sum_upper": 1., "both_exact": True}
    zero = audit.feasibility([row(1., 0.)])
    assert zero["wrong_upper"] == 0. and zero["gold_upper"] == 0.


def test_bounds_do_not_confuse_selection_draw_with_measured_baseline():
    first = audit.feasibility([row(.25, -.5, base_reach=0.)])
    second = audit.feasibility([row(.25, -.5, base_reach=1.)])
    assert first == second
    assert first["wrong_lower"] == .5 and first["wrong_upper"] == 1.


def test_all_intervention_bounds_intersect_and_detect_impossible_joint_events():
    bounds = audit.feasibility([row(.5, -.25), row(-.25, .25)])
    assert bounds["gold_lower"] == .25 and bounds["gold_upper"] == .5
    assert bounds["wrong_lower"] == .25 and bounds["wrong_upper"] == .5
    with pytest.raises(ValueError, match="disjoint"):
        audit.feasibility([row(1., 1.)])


def test_exact_gradient_can_fail_large_radius_gate_but_work_locally():
    proxy = audit.gaussian_region_proxy()
    assert proxy["wrong_gradient"] < 0
    assert proxy["tiny_wrong_directed_gain"] > 0
    assert proxy["finite_wrong_directed_gain"] < 0
    assert proxy["finite_gold_directed_gold_gain"] > 0
    assert proxy["finite_wrong_directed_gold_gain"] > 0


def test_prompt_cluster_bootstrap_reproduces_constant_and_seed():
    assert audit.bootstrap_mean([.25, .25, .25], [0, 0, 1], draws=100) == .25
    first = audit.bootstrap_counts([0, 0, 1], draws=10)
    second = audit.bootstrap_counts([0, 1], draws=10)
    np.testing.assert_array_equal(first[1], second[1])
    assert np.all(first[1].sum(1) == 2)


def test_mean_and_se_use_prompt_means_not_rows():
    stats = audit.mean_se([(0, 1.), (0, 1.), (1, 0.)])
    assert stats["mean"] == .5 and stats["se"] == .5


def test_ranks_average_ties_and_ranking_excludes_constant_outcome_strata():
    np.testing.assert_array_equal(audit.ranks([9, 1, 1, 4]), [3, .5, .5, 2])
    groups = {(0, "first", 0, .5): [row(0., 0., prompt=0, d_p=0., dir="grad"),
                                     row(1., 0., prompt=0, d_p=1., dir="rand0")],
              (1, "first", 0, .5): [row(0., 0., prompt=1, d_p=3., dir="grad"),
                                     row(0., 0., prompt=1, d_p=4., dir="rand0")]}
    stats = audit.ranking(groups, within=True, draws=100)
    assert stats["varied_prefix_eps"] == 1
    assert stats["rho"] == 1. and stats["lower95"] == 1.


def test_duplicate_interventions_rejected():
    r = {"prompt": 0, "role": "first", "t": 0, "eps": .5, "dir": "grad"}
    with pytest.raises(ValueError, match="duplicate"):
        audit.grouped_rows([r, r.copy()])
