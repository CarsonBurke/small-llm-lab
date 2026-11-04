"""``rl.py --baseline q``: the drill's sampled baseline (MLQ 14165) on the
latent arm's Gaussian actions. The critic Q(s_t, z_t) = c(s_t) + u(s_t) .
eps_t has E_pi Q(s_t, .) = c(s_t) exactly; the baseline combines c with the
group's leave-one-out mean by least-squares weights cross-fitted on the
batch's other groups, and depends on no row's own action: the score
estimator stays unbiased."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa.maxrl import maxrl_coefficients
from postraining.latent_jepa.rl import (leave_one_out_mean, parse_args, q_advantage, q_features, q_weights,
                                       value_advantage)
from postraining.tests.test_latent_jepa_rl import gen

REWARDS = torch.tensor([1.0, 0, 0, 1, 0.25, 0.5, 0, 0])


def group_values(width: int, seed: int) -> torch.Tensor:
    """(8, width) critic values whose first column is shared within each group of 4, as c_0 is."""
    c = torch.rand(8, width, generator=gen(seed))
    c[:, 0] = c[::4, 0].repeat_interleave(4)
    return c


def test_q_head_mean_over_actions_is_its_state_value():
    head = P.ActionQ(32, 6, 16, seed=3)
    h, eps = torch.randn(4, 5, 32, generator=gen(1)), torch.randn(4, 5, 6, generator=gen(2))
    c, q = head(h, eps)
    assert torch.equal(c, torch.zeros(4, 5)) and torch.equal(q, torch.zeros(4, 5))
    with torch.no_grad():
        head.out.weight.normal_(generator=gen(3))
        head.out.bias.normal_(generator=gen(4))
    c, q = head(h, eps)
    # Q is affine in eps with intercept c, so E_{eps ~ N(0, I)} Q = c: antithetic draws average to it.
    torch.testing.assert_close((q + head(h, -eps)[1]) / 2, c)
    assert not torch.allclose(q, c)
    # The critic's gradient never reaches the actor's state or the action.
    h.requires_grad_(True)
    eps.requires_grad_(True)
    head(h, eps)[1].sum().backward()
    assert h.grad is None and eps.grad is None and head.out.weight.grad is not None
    # Construction does not touch the global RNG, and the contract records the shape.
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    P.ActionQ(32, 6, 16, seed=3)
    assert torch.equal(torch.rand(3), a)
    assert P.ActionQ(32, 6, 16, seed=3).contract() == {"schema": P.Q_SCHEMA, "state_dim": 32, "latent_dim": 6,
                                                        "width": 16}


def advantage(rewards, c, alpha, beta):
    features, plain = q_features(rewards, leave_one_out_mean(rewards, 4), c)
    return q_advantage(features, plain, torch.tensor([[alpha, beta]]).expand(len(rewards), 2))


def test_q_advantage_spans_leave_one_out_the_value_variate_and_the_drill():
    c = group_values(5, 0)
    features, plain = q_features(REWARDS, leave_one_out_mean(REWARDS, 4), c)
    g = REWARDS.view(-1, 4)
    torch.testing.assert_close(plain[:, 0], REWARDS - ((g.sum(1, keepdim=True) - g) / 3).reshape(-1))
    torch.testing.assert_close(advantage(REWARDS, c, 0.0, 0.0), plain.expand(8, 5))
    assert (features[:, 0, 0] == 0).all()
    # (alpha, 0) is the value control variate with the same values and coefficient.
    torch.testing.assert_close(advantage(REWARDS, c, 0.7, 0.0), value_advantage(REWARDS, 4, c, 0.7)[0])
    # (1, 1) is the drill's b_t = c_t.
    torch.testing.assert_close(advantage(REWARDS, c, 1.0, 1.0), REWARDS[:, None] - c)


def batch(groups: int, width: int, seed: int):
    """Rewards, critic values sharing c_0 within each group of 4, and a ragged action mask."""
    g = gen(seed)
    rewards = torch.rand(groups * 4, generator=g).round(decimals=2)
    c = torch.rand(groups * 4, width, generator=g)
    c[:, 0] = c[::4, 0].repeat_interleave(4)
    lengths = torch.randint(1, width + 1, (groups * 4,), generator=g)
    return rewards, c, torch.arange(width)[None, :] < lengths[:, None]


def test_q_weights_are_each_groups_least_squares_fit_on_the_other_groups():
    rewards, c, m = batch(6, 5, 2)
    features, plain = q_features(rewards, leave_one_out_mean(rewards, 4), c)
    weights = q_weights(features, plain, m, 4)
    assert weights.shape == (24, 2) and weights.dtype == torch.float32
    for group in range(6):
        rows = torch.arange(24) // 4 != group
        f = features[rows][m[rows]].double().numpy()
        y = plain[rows].expand(-1, 5)[m[rows]].double().numpy()
        fit = np.linalg.lstsq(f, y, rcond=None)[0]
        for row in range(4 * group, 4 * group + 4):
            np.testing.assert_allclose(weights[row].numpy(), fit, rtol=1e-5, atol=1e-6)


def test_q_weights_are_minimum_norm_on_a_constant_feature():
    # A fresh (zero) critic: c_t - c_0 is identically zero, so alpha is; beta is the 1-D fit on c_0 - loo.
    rewards, _, m = batch(5, 4, 3)
    features, plain = q_features(rewards, leave_one_out_mean(rewards, 4), torch.zeros(20, 4))
    weights = q_weights(features, plain, m, 4)
    assert (weights[:, 0] == 0).all()
    for group in range(5):
        rows = torch.arange(20) // 4 != group
        f2 = features[rows][..., 1][m[rows]].double()
        y = plain[rows].expand(-1, 4)[m[rows]].double()
        assert float(weights[4 * group, 1]) == pytest.approx(float((f2 * y).sum() / f2.square().sum()), rel=1e-5)


def test_q_baseline_never_sees_its_own_rows_return():
    """A row's own return enters its advantage with coefficient exactly 1, at
    every action, and leaves its group's weights unchanged: b_t reads other
    rows only, the weights only other groups."""
    rewards, c, m = batch(5, 5, 4)
    features, plain = q_features(rewards, leave_one_out_mean(rewards, 4), c)
    weights = q_weights(features, plain, m, 4)
    adv = q_advantage(features, plain, weights)
    for row in range(20):
        moved = rewards.clone()
        moved[row] += 0.37
        f2, p2 = q_features(moved, leave_one_out_mean(moved, 4), c)
        w2 = q_weights(f2, p2, m, 4)
        group = slice(row // 4 * 4, row // 4 * 4 + 4)
        torch.testing.assert_close(w2[group], weights[group], rtol=0, atol=0)
        torch.testing.assert_close(q_advantage(f2, p2, w2)[row] - adv[row], torch.full((5,), 0.37))


def maxrl_terms(rewards, c, m):
    out = maxrl_coefficients(rewards, 4)
    weight = (4 * out.decoder).float()
    features, plain = q_features(rewards, out.level, c)
    weights = q_weights(features, plain, m, 4, weight)
    return out, weight, features, plain, weights


def test_maxrl_q_is_algorithm_one_at_zero_weights_and_its_weighted_fit():
    """Under MaxRL the critic replaces the level m_i only: zero weights give
    N a_i exactly, the drill's (1, 1) gives N c_i (q_i - c_t), and the
    cross-fit is least squares weighted by (N c_i)^2."""
    rewards, c, m = batch(6, 5, 7)
    out, weight, features, plain, weights = maxrl_terms(rewards.double(), c, m)
    torch.testing.assert_close(q_advantage(features, plain, torch.zeros(24, 2), weight),
                               (4 * out.actor).float()[:, None].expand(24, 5))
    torch.testing.assert_close(q_advantage(features, plain, torch.ones(24, 2), weight),
                               weight[:, None] * (rewards[:, None] - c))
    for group in range(6):
        rows = torch.arange(24) // 4 != group
        w = weight[rows][:, None].expand(-1, 5)[m[rows]].double().numpy()
        f = features[rows][m[rows]].double().numpy() * w[:, None]
        y = plain[rows].expand(-1, 5)[m[rows]].double().numpy() * w
        np.testing.assert_allclose(weights[4 * group].numpy(), np.linalg.lstsq(f, y, rcond=None)[0],
                                   rtol=1e-5, atol=1e-6)


def test_maxrl_q_never_sees_its_own_rows_return():
    """A row's own return enters its advantage only through N c_i q_i: its
    weight, level and group's critic weights read other rows only."""
    rewards, c, m = batch(5, 5, 8)
    rewards = rewards.double()
    out, weight, features, plain, weights = maxrl_terms(rewards, c, m)
    adv = q_advantage(features, plain, weights, weight)
    for row in range(20):
        moved = rewards.clone()
        moved[row] = 1 - moved[row]
        out2, weight2, f2, p2, w2 = maxrl_terms(moved, c, m)
        group = slice(row // 4 * 4, row // 4 * 4 + 4)
        assert float(weight2[row]) == float(weight[row]) and float(out2.level[row]) == float(out.level[row])
        torch.testing.assert_close(w2[group], weights[group], rtol=0, atol=0)
        torch.testing.assert_close(q_advantage(f2, p2, w2, weight2)[row] - adv[row],
                                   torch.full((5,), float(weight[row] * (moved[row] - rewards[row]))))


def test_parse_args_q_baseline():
    base = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000"]
    latent = base + ["--arm", "latent", "--estimator", "score", "--initial-std", "0.1", "--think-slots", "8"]
    assert parse_args(latent + ["--baseline", "q"]).baseline == "q"
    # The critic fits the training return itself, E[R | z] under --reward marginal.
    assert parse_args(latent + ["--baseline", "q", "--reward", "marginal", "--train-encoder"]).baseline == "q"
    for bad in (latent + ["--baseline", "q", "--mask-score"],
                base + ["--arm", "token", "--estimator", "score", "--temperature", "1.0", "--baseline", "q"],
                base + ["--arm", "latent", "--estimator", "sft", "--initial-std", "0.1", "--baseline", "q"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# -- --q-credit action_value: Q(s_t, a_t) in place of the row's return -------
def test_action_value_credit_is_maxrl_at_the_realized_return_and_minus_the_level_at_zero():
    from postraining.latent_jepa.rl import q_value_advantage

    maxrl = maxrl_coefficients(REWARDS.double(), 4)
    w = (4 * maxrl.decoder).float()
    # Q equal to each row's return: exactly Algorithm 1's coefficient N a_i = N c_i (q_i - m_i), on every action.
    oracle = q_value_advantage(REWARDS[:, None].expand(8, 3), maxrl.level, w)
    torch.testing.assert_close(oracle, (4 * maxrl.actor).float()[:, None].expand(8, 3), rtol=0, atol=1e-6)
    # A fresh critic (zero head): -w m, the same on every action of a row, which has no expected gradient.
    torch.testing.assert_close(q_value_advantage(torch.zeros(8, 3), maxrl.level, w),
                               (-w * maxrl.level.float())[:, None].expand(8, 3))
    # Under the expected objective: Q minus the leave-one-out mean, unweighted.
    loo = leave_one_out_mean(REWARDS, 4)
    q = torch.rand(8, 3, generator=gen(5), requires_grad=True)
    out = q_value_advantage(q, loo)
    assert not out.requires_grad
    torch.testing.assert_close(out, q.detach() - loo[:, None])


def test_action_value_credit_steps_the_mean_along_the_critics_action_gradient():
    """Q = c + u . eps under the Gaussian policy: E[(Q - m) d log pi / d mu]
    = u / sigma (Stein's lemma), and E[(Q - m) d log pi / d sigma] = 0: the
    std head gets no expected step, and c - m none either."""
    n, k = 400_000, 3
    eps = torch.randn(n, k, generator=gen(6), dtype=torch.float64)
    c, m, u, sigma = 0.3, 0.55, torch.tensor([0.2, -0.1, 0.05], dtype=torch.float64), 0.1
    coef = c + eps @ u - m
    # d log N(z; mu, sigma) / d mu = eps / sigma, / d sigma = (eps^2 - 1) / sigma.
    torch.testing.assert_close((coef[:, None] * eps / sigma).mean(0), u / sigma, rtol=0, atol=0.03)
    torch.testing.assert_close((coef[:, None] * (eps.square() - 1) / sigma).mean(0),
                               torch.zeros(k, dtype=torch.float64), rtol=0, atol=0.03)
    # Without the action term the coefficient's expected mean step vanishes.
    torch.testing.assert_close(((c - m) * eps / sigma).mean(0), torch.zeros(k, dtype=torch.float64),
                               rtol=0, atol=0.01)


def test_parse_args_q_credit():
    base = ["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score"]
    assert parse_args(base).q_credit == "control_variate"
    args = parse_args(base + ["--q-credit", "action_value"])
    assert (args.q_credit, args.baseline, args.objective) == ("action_value", "q", "maxrl")
    for bad in (["--q-credit", "action_value", "--baseline", "group"],
                ["--q-credit", "action_value", "--mask-score"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad)


@pytest.mark.parametrize("credit", ["control_variate", "action_value"])
def test_q_credit_weights_each_coefficient_by_the_row_weight_once(credit):
    """Regression (MLQ 15440, profile_q): the control variate's coefficient is
    w ((G - m) - alpha (c_t - c_0) - beta (c_0 - m)), the action value's
    w (Q - m), and the reference w (G - m): never w^2 (G - m)."""
    from postraining.latent_jepa.rl import q_credit_advantage, q_features

    g = torch.Generator().manual_seed(11)
    B, W, group = 8, 5, 4
    rewards = torch.rand(B, generator=g)
    level = torch.rand(B, generator=g)
    c = torch.rand(B, W, generator=g)
    q = torch.rand(B, W, generator=g)
    w = torch.rand(B, generator=g) * 3 + 0.25  # nonuniform, far from 1
    weights = torch.randn(B, 2, generator=g)
    features, plain = q_features(rewards, level, c)
    advantage, reference = q_credit_advantage(credit, features, plain, weights, q, level, w)
    gm = (rewards - level)[:, None]
    torch.testing.assert_close(reference, (w[:, None] * gm).expand(B, W))
    if credit == "control_variate":
        b = weights[:, None, 0] * (c - c[:, :1]) + weights[:, None, 1] * (c[:, :1] - level[:, None])
        torch.testing.assert_close(advantage, w[:, None] * (gm - b))
        # A zero control variate is the group baseline itself: variance reduction exactly 0.
        zero, ref = q_credit_advantage(credit, features, plain, torch.zeros_like(weights), q, level, w)
        torch.testing.assert_close(zero, ref)
    else:
        torch.testing.assert_close(advantage, w[:, None] * (q - level[:, None]))
    unweighted, ref = q_credit_advantage(credit, features, plain, weights, q, level, None)
    torch.testing.assert_close(advantage, w[:, None] * unweighted)
    torch.testing.assert_close(ref, gm.expand(B, W))
