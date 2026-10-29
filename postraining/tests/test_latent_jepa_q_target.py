"""``q_target``: the stein target's per-sample gradients have the return
target's expectation, and smaller variance when G carries noise the action
does not cause."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa.q_target import q_loss
from postraining.tests.test_latent_jepa_rl import gen


def per_sample_grads(target, c0, u0, eps, g, d):
    """Each sample's gradient of its own loss in (c, u), (n, 1 + k)."""
    n, k = eps.shape
    c = c0.expand(n).clone().requires_grad_(True)
    u = u0.expand(n, k).clone().requires_grad_(True)
    valid = torch.ones(n, 1, dtype=torch.bool)
    loss = q_loss(target, c[:, None], u[:, None], eps[:, None], g, valid, d[:, None]) * n
    gc, gu = torch.autograd.grad(loss, (c, u))
    return torch.cat([gc[:, None], gu], 1)


def test_stein_target_has_the_return_targets_expected_gradient_at_lower_variance():
    """G = V + a . eps + 0.5 (eps_0^2 - 1) + noise (later actions', the
    decoder's): d = a + (eps_0, 0, ...), E[d] = E[G eps] = a."""
    n, k = 400_000, 3
    eps = torch.randn(n, k, generator=gen(1), dtype=torch.float64)
    a = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64)
    g = 0.4 + eps @ a + 0.5 * (eps[:, 0].square() - 1) + 0.5 * torch.randn(n, generator=gen(2), dtype=torch.float64)
    d = a.expand(n, k).clone()
    d[:, 0] += eps[:, 0]
    c0, u0 = torch.tensor(0.1, dtype=torch.float64), torch.tensor([0.0, 0.1, 0.0], dtype=torch.float64)
    ret, st = per_sample_grads("return", c0, u0, eps, g, d), per_sample_grads("stein", c0, u0, eps, g, d)
    expected = torch.cat([2 * (c0 - 0.4)[None], 2 * (u0 - a)])
    for grads in (ret, st):
        se = grads.std(0) / n ** 0.5
        assert ((grads.mean(0) - expected).abs() < 5 * se + 1e-12).all(), (grads.mean(0), expected)
    assert (st.var(0)[1:] < 0.5 * ret.var(0)[1:]).all()


def test_q_loss_masks_invalid_actions_and_requires_d_for_stein():
    c, u, eps = torch.zeros(2, 3), torch.zeros(2, 3, 2), torch.ones(2, 3, 2)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    g = torch.tensor([1.0, 2.0])
    assert q_loss("return", c, u, eps, g, valid) == pytest.approx((1 + 1 + 4) / 3)
    with pytest.raises(ValueError, match="derivatives"):
        q_loss("stein", c, u, eps, g, valid)
    with pytest.raises(ValueError, match="unknown"):
        q_loss("pathwise", c, u, eps, g, valid)


def test_stein_tags_read_the_critics_alignment_with_the_derivatives():
    """u = u* / 2 at every action of a synthetic batch with d = u* + noise:
    gain = 2 u . u* - |u|^2 = 0.75 |u*|^2, and the first thought's U-statistic
    recovers |u*|^2 and u . u* (cos 1)."""
    from postraining.latent_jepa.rl import stein_tags

    prompts, group, width, k = 2000, 8, 3, 4
    ustar = torch.randn(prompts, 1, 1, k, generator=gen(3)).expand(prompts, group, width, k).reshape(-1, width, k)
    d = ustar + torch.randn(prompts * group, width, k, generator=gen(4))
    valid = torch.ones(prompts * group, width, dtype=torch.bool)
    tags = stein_tags(ustar / 2, d, valid, group, think=2)
    assert tags["stein/gain"] == pytest.approx(0.75 * k, rel=0.03)
    assert tags["stein/first_ustar_sq"] == pytest.approx(k, rel=0.05)
    cos = tags["stein/first_u_dot_ustar"] / (tags["stein/first_u_sq"] * tags["stein/first_ustar_sq"]) ** 0.5
    assert cos == pytest.approx(1, abs=0.05) and "stein/gain_think" in tags and "stein/gain_answer" in tags


def test_parse_args_stein_target_needs_the_marginal_q_critic():
    from postraining.latent_jepa.rl import parse_args

    base = ["--run-dir", "u", "--pretrain", "u", "--arm", "latent", "--estimator", "score"]
    args = parse_args(base + ["--baseline", "q", "--reward", "marginal", "--q-target", "stein"])
    assert args.q_target == "stein" and parse_args(base).q_target == "return"
    for other in (["--baseline", "group", "--reward", "marginal"], ["--baseline", "q", "--reward", "exact"]):
        with pytest.raises(SystemExit):
            parse_args(base + other + ["--q-target", "stein"])


def test_transition_gate_needs_a_resolved_gain_and_an_aligned_first_thought():
    from postraining.latent_jepa.rl import transition_gate

    g = torch.Generator().manual_seed(0)
    n = 1000
    gain = (0.01 + 0.05 * torch.randn(n, generator=g)).tolist()  # mean 0.01, SE ~ 0.0016: z ~ 6
    aligned = [[x, 0.5, 1.0, 1.0] for x in gain]  # cos 0.5
    assert transition_gate(aligned, n, 2.0, 0.1)["passed"]
    off = transition_gate([[x, 0.05, 1.0, 1.0] for x in gain], n, 2.0, 0.1)
    assert not off["passed"] and off["reason"] == "cos"
    noise = transition_gate([[x - 0.01, 0.5, 1.0, 1.0] for x in gain], n, 2.0, 0.1)
    assert not noise["passed"] and noise["reason"] == "gain"
    short = transition_gate(aligned[:10], n, 2.0, 0.1)
    assert not short["passed"] and "window" in short["reason"]
    # Only the last window counts: an early bad stretch does not.
    assert transition_gate([[-1.0, -1.0, 1.0, 1.0]] * 500 + aligned, n, 2.0, 0.1)["passed"]
    assert not transition_gate([[x, 0.5, 1.0, 0.0] for x in gain], n, 2.0, 0.1)["passed"]  # cos undefined


def test_parse_args_q_gate_qualifies_a_stein_warmup():
    from postraining.latent_jepa.rl import parse_args

    base = ["--run-dir", "u", "--pretrain", "u", "--arm", "latent", "--estimator", "score", "--baseline", "q",
            "--reward", "marginal"]
    assert parse_args(base + ["--q-target", "stein", "--q-warmup-seconds", "720", "--q-gate"]).q_gate
    for other in (["--q-gate"], ["--q-target", "stein", "--q-gate"], ["--q-warmup-seconds", "720", "--q-gate"]):
        with pytest.raises(SystemExit):
            parse_args(base + other)
