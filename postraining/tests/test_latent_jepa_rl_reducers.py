"""Scalar/tensor reducer invariants; no neural models or rollouts execute."""
import itertools

import pytest
import torch

from postraining.latent_jepa.rl import group_advantage, masked_mean, trajectory_mean


def test_trajectory_mean_sums_nodes_and_averages_fixed_rows():
    values = torch.tensor([[1.0, 3.0, 100.0], [2.0, 5.0, 7.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    result = trajectory_mean(values, valid)
    assert float(result.detach()) == pytest.approx(9.0)
    gradient = torch.autograd.grad(result, values)[0]
    torch.testing.assert_close(gradient, valid.float() / 2)
    # KL telemetry's existing reducer intentionally remains per action.
    assert float(masked_mean(values, valid).detach()) == pytest.approx(18 / 5)


def expected_group_score_gradient(reducer, lengths=(1, 2, 10)):
    logits = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    logp = logits.log_softmax(0)
    probabilities = logp.detach().exp()
    rewards = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    expectation = torch.zeros_like(logits)
    for actions in itertools.product(range(3), repeat=2):
        taken = torch.tensor(actions)
        row_lengths = torch.tensor([lengths[a] for a in actions])
        valid = torch.arange(max(lengths))[None] < row_lengths[:, None]
        # The first decision is stochastic; subsequent deterministic tokens
        # have likelihood ratio one and zero score derivative.
        log_ratio = torch.zeros(2, max(lengths), dtype=torch.float64)
        log_ratio[:, 0] = logp[taken] - logp[taken].detach()
        advantage = group_advantage(rewards[taken], 2)
        loss = reducer(-advantage[:, None] * log_ratio.exp(), valid)
        ascent = -torch.autograd.grad(loss, logits, retain_graph=True)[0]
        expectation += probabilities[taken].prod() * ascent
    return expectation


def test_fixed_trajectory_reducer_preserves_terminal_reward_direction_with_variable_lengths():
    expected = torch.tensor([-1 / 9, 1 / 18, 1 / 18], dtype=torch.float64)
    actual = expected_group_score_gradient(trajectory_mean)
    torch.testing.assert_close(actual, expected)
    # Including each sample in its own group mean scales by (G-1)/G.
    reward_gradient = torch.tensor([-2 / 9, 1 / 9, 1 / 9], dtype=torch.float64)
    torch.testing.assert_close(actual, 0.5 * reward_gradient)
    assert actual[1] == actual[2]


def test_random_action_denominator_changes_direction_not_only_scale():
    biased = expected_group_score_gradient(masked_mean)
    expected = torch.tensor([-1 / 27 - 1 / 99, 1 / 27, 1 / 99], dtype=torch.float64)
    torch.testing.assert_close(biased, expected)
    assert float(biased[1] / biased[2]) == pytest.approx(11 / 3)
    fixed = expected_group_score_gradient(trajectory_mean)
    assert not torch.allclose(biased / biased.norm(), fixed / fixed.norm())


def test_fixed_trajectory_estimator_is_invariant_to_zero_score_continuation_length():
    short_long = expected_group_score_gradient(trajectory_mean, lengths=(1, 2, 10))
    long_short = expected_group_score_gradient(trajectory_mean, lengths=(1, 10, 2))
    torch.testing.assert_close(short_long, long_short)
    biased = expected_group_score_gradient(masked_mean, lengths=(1, 10, 2))
    assert biased[2] > biased[1]


def test_constant_length_action_reduction_is_only_a_fixed_scale():
    fixed = expected_group_score_gradient(trajectory_mean, lengths=(4, 4, 4))
    per_action = expected_group_score_gradient(masked_mean, lengths=(4, 4, 4))
    torch.testing.assert_close(per_action, fixed / 4)
