"""``maxrl.py``: MaxRL's Algorithm 1 (arXiv 2602.02710v3) integrated
exactly over the decoder's draws. Given the latents, r_i ~ Bernoulli(q_i)
independently; the actor coefficients are E[(r_i / K - 1 / N) 1(K > 0)]
and the decoder coefficients the gradient of E[H_K - 1(K > 0) / N],
checked against enumeration over every assignment of the rewards."""

from __future__ import annotations

import itertools

import pytest
import torch

from postraining.latent_jepa.marginal import linear_control, linear_credit
from postraining.latent_jepa.maxrl import leave_one_out_products, maxrl_coefficients, maxrl_objective, repeated_maxrl_coefficients
from postraining.latent_jepa.rl import parse_args


def assignments(n: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product((0.0, 1.0), repeat=n)), dtype=torch.float64)


def enumerated(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One group's (actor, decoder) coefficients by enumeration: the actor's
    E[(r_i / K - 1 / N) 1(K > 0)], the decoder's d/dq_i E[H_K - 1(K > 0) / N]."""
    n = q.numel()
    r = assignments(n)
    q = q.clone().requires_grad_(True)
    prob = torch.where(r.bool(), q, 1 - q).prod(1)
    k = r.sum(1)
    weight = torch.where(k[:, None] > 0, r / k.clamp(min=1)[:, None] - 1 / n, 0.0)
    actor = (prob[:, None] * weight).sum(0)
    harmonic = torch.tensor([sum(1 / j for j in range(1, int(m) + 1)) for m in k.tolist()], dtype=torch.float64)
    potential = (prob * (harmonic - (k > 0).double() / n)).sum()
    (decoder,) = torch.autograd.grad(potential, q)
    return actor.detach(), decoder


GROUPS = [torch.tensor([0.3, 0.05, 0.9, 0.5], dtype=torch.float64),
          torch.tensor([0.0, 1.0, 0.2, 0.7], dtype=torch.float64),
          torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
          torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
          torch.tensor([1e-12, 0.0, 3e-9, 0.0], dtype=torch.float64)]


@pytest.mark.parametrize("q", GROUPS)
def test_coefficients_are_algorithm_ones_conditional_expectation(q):
    actor, decoder, any_success, _ = maxrl_coefficients(q, 4)
    a, c = enumerated(q)
    torch.testing.assert_close(actor, a, rtol=0, atol=1e-15)
    torch.testing.assert_close(decoder, c, rtol=0, atol=1e-14)
    # P(K > 0) summed over the assignments with a success: no cancellation at tiny q.
    r = assignments(4)
    exact = torch.where(r.bool(), q, 1 - q).prod(1)[r.sum(1) > 0].sum()
    torch.testing.assert_close(any_success, exact[None], rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_groups_take_ceil_half_nodes_exactly(n):
    q = torch.rand(n, generator=torch.Generator().manual_seed(n), dtype=torch.float64)
    actor, decoder, *_ = maxrl_coefficients(q, n)
    a, c = enumerated(q)
    torch.testing.assert_close(actor, a, rtol=0, atol=1e-15)
    torch.testing.assert_close(decoder, c, rtol=0, atol=1e-14)
    assert abs(float(actor.sum())) < 1e-15 and bool(((n * decoder >= 1) & (n * decoder <= n - 1)).all())


def test_sixteen_heterogeneous_trajectories_and_a_batch_of_groups():
    gen = torch.Generator().manual_seed(0)
    q = torch.rand(2, 16, generator=gen, dtype=torch.float64) ** 3
    q[1, :5] = 0.0
    q[1, 7] = 1.0
    actor, decoder, *_ = maxrl_coefficients(q.reshape(-1), 16)
    for g in range(2):
        a, c = enumerated(q[g])
        torch.testing.assert_close(actor.view(2, 16)[g], a, rtol=0, atol=1e-14)
        torch.testing.assert_close(decoder.view(2, 16)[g], c, rtol=0, atol=1e-13)


def test_binary_rewards_reduce_to_algorithm_one():
    r = torch.tensor([1.0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float64)
    actor = maxrl_coefficients(r, 4)[0].view(3, 4)
    k = r.view(3, 4).sum(1, keepdim=True)
    expect = torch.where(k > 0, r.view(3, 4) / k.clamp(min=1) - 1 / 4, 0.0)
    # All-failure and all-success groups give zero actor signal.
    torch.testing.assert_close(actor, expect, rtol=0, atol=1e-15)


def test_pairs_are_the_leave_one_out_expected_reward_gradient():
    """N = 2 targets J_1 = p: the actor's N a_i is q_i - q_other, the
    decoder's N c_i is 1, the unbiased gradient of the expected reward."""
    q = torch.tensor([0.3, 0.8, 0.0, 0.6, 1.0, 1.0], dtype=torch.float64)
    actor, decoder, *_ = maxrl_coefficients(q, 2)
    torch.testing.assert_close(2 * actor, q - q.view(3, 2).flip(1).reshape(-1), rtol=0, atol=1e-15)
    torch.testing.assert_close(2 * decoder, torch.ones(6, dtype=torch.float64), rtol=0, atol=1e-15)


def test_equal_soft_probabilities_give_no_actor_signal_but_a_decoder_one():
    actor, decoder, *_ = maxrl_coefficients(torch.full((16,), 0.2, dtype=torch.float64), 16)
    torch.testing.assert_close(actor, torch.zeros(16, dtype=torch.float64), rtol=0, atol=1e-15)
    assert (decoder > 0).all()


def test_coefficients_are_permutation_equivariant_and_need_float64_in_bounds():
    gen = torch.Generator().manual_seed(1)
    q = torch.rand(16, generator=gen, dtype=torch.float64)
    perm = torch.randperm(16, generator=gen)
    for full, permuted in zip(maxrl_coefficients(q, 16)[:2], maxrl_coefficients(q[perm], 16)[:2]):
        torch.testing.assert_close(full[perm], permuted, rtol=0, atol=1e-15)
    for bad in (1.5, -0.01, float("nan")):
        with pytest.raises(ValueError, match="success probabilities"):
            maxrl_coefficients(torch.tensor([0.5, bad], dtype=torch.float64), 2)
    # float32 rounding past 1 is the probability 1.
    rounded = maxrl_coefficients(torch.tensor([1 + 1e-7, 0.5], dtype=torch.float64), 2)
    for x, y in zip(rounded, maxrl_coefficients(torch.tensor([1.0, 0.5], dtype=torch.float64), 2)):
        assert torch.equal(x, y)
    with pytest.raises(ValueError, match="group of 2"):
        maxrl_coefficients(q, 1)


def test_leave_one_out_products_are_exact_at_zero_factors():
    f = torch.tensor([[2.0, 0.0, 3.0, 5.0], [0.0, 0.0, 1.0, 4.0]], dtype=torch.float64)
    expect = torch.stack([torch.stack([torch.cat([row[:i], row[i + 1:]]).prod() for i in range(4)]) for row in f])
    assert torch.equal(leave_one_out_products(f), expect)


def test_parse_args_maxrl():
    base = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000"]
    latent = base + ["--arm", "latent", "--estimator", "score", "--initial-std", "0.1", "--think-slots", "8"]
    assert parse_args(latent).objective == "maxrl"
    assert parse_args(latent + ["--objective", "expected"]).objective == "expected"
    # The q critic replaces MaxRL's level m_i outside its normalization; the other baselines stay expected.
    assert parse_args(latent + ["--baseline", "q"]).objective == "maxrl"
    assert parse_args(latent + ["--baseline", "q", "--objective", "expected"]).objective == "expected"
    assert parse_args(latent + ["--baseline", "loo", "--objective", "expected"]).objective == "expected"
    # The token arm's score estimator takes it too (binary rewards: Algorithm 1 exactly); pathwise and SFT do not.
    token = base + ["--arm", "token", "--estimator", "score", "--temperature", "1.0"]
    assert parse_args(token).objective == "maxrl"
    assert parse_args(base + ["--arm", "latent", "--estimator", "sft", "--initial-std", "0.1"]).objective == "expected"
    args = parse_args(latent + ["--objective", "maxrl", "--train-encoder", "--train-decoder"])
    assert args.objective == "maxrl" and args.reward == "marginal"
    assert parse_args(latent + ["--objective", "maxrl", "--reward", "exact"]).reward == "exact"
    for bad in (latent + ["--objective", "maxrl", "--baseline", "loo"], latent + ["--baseline", "loo"],
                latent + ["--baseline", "value"], latent + ["--mask-score", "--reward", "exact"],
                latent + ["--objective", "maxrl", "--group", "1"], token + ["--baseline", "value"],
                base + ["--arm", "latent", "--estimator", "sft", "--initial-std", "0.1", "--objective", "maxrl"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_actor_is_its_weight_times_q_minus_a_level_free_of_q():
    """N a_i = N c_i (q_i - m_i) with N c_i and m_i read from the other rows:
    a critic can replace m_i without touching the weight or the objective."""
    q = torch.rand(32, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    q[3], q[17] = 0.0, 1.0
    out = maxrl_coefficients(q, 16)
    torch.testing.assert_close(16 * out.actor, 16 * out.decoder * (q - out.level), rtol=0, atol=1e-14)
    for row in (0, 3, 17, 31):
        moved = q.clone()
        moved[row] = 1 - moved[row]
        again = maxrl_coefficients(moved, 16)
        torch.testing.assert_close(again.decoder[row], out.decoder[row], rtol=0, atol=1e-15)
        torch.testing.assert_close(again.level[row], out.level[row], rtol=0, atol=1e-15)
    # Binary rewards: k other successes give m = (k + 1) / N for k > 0, 0 for k = 0.
    r = torch.tensor([1.0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.float64)
    torch.testing.assert_close(maxrl_coefficients(r, 4).level,
                               torch.tensor([0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75], dtype=torch.float64))


def test_repeated_coefficients_match_identical_rows_and_differentiate_the_objective():
    q = torch.tensor([.3, .0, .9, 1.0, 1e-9], dtype=torch.float64)
    for n in (2, 16, 64):
        got = repeated_maxrl_coefficients(q, n)
        full = maxrl_coefficients(q.repeat_interleave(n), n)
        for a, b in ((got.decoder, full.decoder[::n]), (got.level, full.level[::n]), (got.any_success, full.any_success)):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert got.actor.abs().max() < 1e-12
        x = q.clone().requires_grad_(True)
        maxrl_objective(x.repeat_interleave(n), n).sum().backward()
        assert torch.allclose(n * got.decoder, x.grad)


def test_repeated_coefficients_approach_the_gradient_of_log_q_above_the_floor():
    n = 1 << 16
    q = torch.tensor([.01, .1, .5], dtype=torch.float64)
    torch.testing.assert_close(n * repeated_maxrl_coefficients(q, n).decoder, 1 / q, rtol=1e-12, atol=0)
    assert n * repeated_maxrl_coefficients(torch.zeros(1, dtype=torch.float64), n).decoder == n - 1


def test_linear_control_keeps_the_score_gradient_and_removes_its_first_order_noise():
    # Two slots, q nonlinear and coupled, the second mean depending on the first action as a rollout's does.
    torch.manual_seed(0)
    theta = torch.tensor([.3, -.2, .5], dtype=torch.float64, requires_grad=True)
    sigma, rows = .1, 400000
    a = torch.randn(rows, 2, 1, dtype=torch.float64) * sigma

    def means(z1):
        return torch.stack([theta[0].expand_as(z1), theta[1] + theta[2] * z1], 1)[..., None]

    def q(z):
        return torch.sigmoid(z[:, 0, 0] * 2 + z[:, 1, 0] * 3 + z[:, 0, 0] * z[:, 1, 0])

    z1 = theta[0].detach() + a[:, 0, 0]
    mu = means(z1)
    z = mu.detach() + a
    valid = torch.ones(rows, 2, dtype=torch.bool)
    value = q(z).detach()
    log_prob = -((z - mu) ** 2).sum((1, 2)) / (2 * sigma**2)
    score, = torch.autograd.grad((value * log_prob).mean(), theta, retain_graph=True)
    mean_z = means(theta[0].detach()[None]).detach()
    leaf = mean_z.clone().requires_grad_(True)
    g, = torch.autograd.grad(q(leaf).sum(), leaf)
    g = g.expand(rows, -1, -1)
    f = linear_credit(g, a, valid)
    residual, = torch.autograd.grad(((value - f).detach() * log_prob).mean() + linear_control(mu, g, valid).mean(), theta)
    torch.testing.assert_close(residual, score, rtol=.03, atol=.01)
    y = value - value.mean()
    assert float((y - (f - f.mean())).square().mean() / y.square().mean()) < .5
