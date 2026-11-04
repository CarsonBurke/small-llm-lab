"""Pure scalar/quadrature correctness; no neural models or training."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "proxy_latent_jepa_critic_estimators.py"
SPEC = importlib.util.spec_from_file_location("critic_estimator_proxy", SCRIPT)
proxy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(proxy)


def test_threshold_expected_reward_gradient_matches_normal_cdf_finite_difference():
    mu, sigma, threshold = 0.2, 0.7, -0.1

    def expected_reward(mean):
        return 0.5 * math.erfc((threshold - mean) / (sigma * math.sqrt(2)))

    h = 1e-5
    derivative = (expected_reward(mu + h) - expected_reward(mu - h)) / (2 * h)
    assert proxy.true_mean_gradient(mu, sigma, threshold) == pytest.approx(derivative, abs=1e-10)


@pytest.mark.parametrize("mu,sigma,threshold", [(0.0, 1.0, 0.0), (0.2, 0.7, -0.1), (-0.8, 1.3, 0.4)])
def test_score_and_hybrid_integrate_to_analytic_gradient_for_each_prescribed_critic(mu, sigma, threshold):
    result = proxy.analyze(mu, sigma, threshold)
    truth = result["true_mean_gradient"]
    assert result["pure_score"]["mean"] == pytest.approx(truth, abs=2e-12)
    for entry in result["proxies"].values():
        assert entry["hybrid"]["mean"] == pytest.approx(truth, abs=2e-12)
        assert entry["pathwise_only"]["mean"] + entry["score_residual_only"]["mean"] == pytest.approx(truth, abs=2e-12)


def test_wrong_critic_can_reverse_pathwise_mean_and_increase_hybrid_variance():
    result = proxy.analyze()
    wrong = result["proxies"]["decreasing_sigmoid"]
    assert result["true_mean_gradient"] > 0 > wrong["pathwise_only"]["mean"]
    assert wrong["hybrid"]["variance"] > result["pure_score"]["variance"]
    assert result["proxies"]["increasing_sigmoid"]["hybrid"]["variance"] < result["pure_score"]["variance"]


def test_constant_half_has_known_absolute_normal_moments():
    # Hybrid with q=1/2 at mu=c=0,sigma=1 is |z|/2.
    result = proxy.analyze()
    entry = result["proxies"]["constant_half"]
    assert entry["pathwise_only"]["mean"] == 0
    assert entry["hybrid"]["mean"] == pytest.approx(1 / math.sqrt(2 * math.pi), abs=1e-13)
    assert entry["hybrid"]["variance"] == pytest.approx(0.25 - 1 / (2 * math.pi), abs=1e-13)


def test_quadrature_splits_threshold_without_sampling_or_renormalization():
    z, score, weights = proxy.quadrature(mu=0.3, sigma=0.8, threshold=0.1)
    assert len(z) == 512
    assert np.all(weights > 0)
    assert weights.sum() == pytest.approx(1, abs=2e-14)
    assert weights @ score == pytest.approx(0, abs=1e-14)
    assert np.any(z < 0.1) and np.any(z > 0.1)
    first, second = proxy.analyze(order=128), proxy.analyze(order=256)
    for name in first["proxies"]:
        assert first["proxies"][name]["hybrid"]["variance"] == pytest.approx(
            second["proxies"][name]["hybrid"]["variance"], abs=2e-12)


def test_scalar_surrogate_requires_detached_residual_and_recorded_score_action():
    mu0, sigma, eps, threshold = 0.2, 0.7, 0.4, 0.0
    z0 = mu0 + sigma * eps
    reward = float(z0 > threshold)

    def q(value):
        return 1 / (1 + math.exp(-4 * value))

    def log_pi(action, mean):
        return -0.5 * ((action - mean) / sigma) ** 2 - math.log(sigma * math.sqrt(2 * math.pi))

    residual = reward - q(z0)
    derivative_q = 4 * q(z0) * (1 - q(z0))
    expected = derivative_q + (z0 - mu0) / sigma ** 2 * residual

    def correct_surrogate(mean):
        return q(mean + sigma * eps) + log_pi(z0, mean) * residual

    def wrong_live_residual(mean):
        live = mean + sigma * eps
        return q(live) + log_pi(z0, mean) * (reward - q(live))

    def wrong_live_score_action(mean):
        live = mean + sigma * eps
        return q(live) + log_pi(live, mean) * residual

    def derivative(function):
        h = 1e-5
        return (function(mu0 + h) - function(mu0 - h)) / (2 * h)

    assert derivative(correct_surrogate) == pytest.approx(expected, abs=1e-9)
    assert abs(derivative(wrong_live_residual) - expected) > 0.01
    assert derivative(wrong_live_score_action) == pytest.approx(derivative_q, abs=1e-9)
    assert abs(derivative(wrong_live_score_action) - expected) > 0.01


def test_exact_enumeration_exposes_random_length_reweighting():
    example = proxy.trajectory_length_counterexample()
    truth = np.asarray(example["true_expected_terminal_reward_gradient"])
    fixed = np.asarray(example["group_centered_fixed_trajectory_mean"])
    random_actions = np.asarray(example["group_centered_random_valid_action_mean"])
    np.testing.assert_allclose(truth, [-2 / 9, 1 / 9, 1 / 9], atol=1e-15)
    np.testing.assert_allclose(fixed, truth / 2, atol=1e-15)
    np.testing.assert_allclose(random_actions, [-1 / 27 - 1 / 99, 1 / 27, 1 / 99], atol=1e-15)
    assert random_actions[1] != pytest.approx(random_actions[2])
    assert example["true_expected_reward_divided_by_length_gradient"][2] < 0 < random_actions[2]


@pytest.mark.parametrize("sigma", [0, -1])
def test_invalid_scale_is_rejected(sigma):
    with pytest.raises(ValueError, match="positive"):
        proxy.true_mean_gradient(0, sigma, 0)
