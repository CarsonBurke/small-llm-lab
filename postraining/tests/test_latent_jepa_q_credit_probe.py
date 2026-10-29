"""``q_credit_probe.py``'s estimators and statistics: the credits'
identities, Q-Prop's analytic term, the unbiased U-statistics, the causal
adjoint and action-signal measurements, and the capacity heads (CPU; the
probe itself runs on CUDA through mlq, its derivative checked by finite
differences in ``test_latent_jepa_q_credit_probe_cuda.py``)."""

from __future__ import annotations

import math

import pytest
import torch

from postraining.latent_jepa.action_derivatives import causal_adjoint, replay
from postraining.latent_jepa.maxrl import maxrl_coefficients
from postraining.latent_jepa.q_credit_probe import (CREDITS, credit_coefficients, fit_capacity, gradient_summary,
                                                    gram_matrix, jackknife, next_values, pad_columns, qprop_analytic,
                                                    ratio_r2, stein_signal, summary, u_statistics, warmup_batches)
from postraining.latent_jepa.text import think_columns
from postraining.tests.test_latent_jepa_rl import gen

G = torch.tensor([1.0, 0, 0.5, 0.25, 0.75, 0, 0, 0.1])
VALID = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]] * 2, dtype=torch.bool)


def test_next_value_is_the_next_columns_and_the_return_after_the_last_action():
    c = torch.arange(32.0).view(8, 4)
    nxt = next_values(c, VALID, G)
    assert nxt[0, 0] == c[0, 1] and nxt[0, 1] == c[0, 2] and nxt[0, 2] == G[0]
    assert nxt[1, 1] == G[1] and nxt[2, 3] == G[2] and nxt[3, 0] == G[3]


def test_credit_identities():
    mx = maxrl_coefficients(G.double(), 4)
    w, m = (4 * mx.decoder).float(), mx.level.float()
    c = torch.rand(8, 4, generator=gen(1))
    q = c + 0.1 * torch.randn(8, 4, generator=gen(2))
    coefs = credit_coefficients(G, m, w, c, q, VALID, torch.zeros(8, 4))
    assert set(coefs) == set(CREDITS)
    torch.testing.assert_close(coefs["return"], (4 * mx.actor).float()[:, None].expand(8, 4), rtol=0, atol=1e-6)
    # The requested credit is the return's at Q = G, and its parts add up.
    at_g = credit_coefficients(G, m, w, c, G[:, None].expand(8, 4), VALID, torch.zeros(8, 4))
    torch.testing.assert_close(at_g["action_value"], at_g["return"])
    torch.testing.assert_close(coefs["action_value"], coefs["action_advantage"] + w[:, None] * (c - m[:, None]))
    torch.testing.assert_close(coefs["qprop"] + coefs["action_value"], coefs["return"])
    # The TD credits telescope along a row: sum_t (c_{t+1} - c_t) = G - c_0.
    td = (coefs["value_td"] * VALID).sum(1) / w
    torch.testing.assert_close(td, G - c[:, 0], rtol=0, atol=1e-5)


def test_qprop_analytic_gradient_is_the_critics_action_gradient():
    w = torch.tensor([2.0, 0.5])
    u, sigma = torch.randn(2, 3, 4, generator=gen(3)), torch.rand(2, 3, 4, generator=gen(4)) + 0.1
    mu = torch.randn(2, 3, 4, generator=gen(5), requires_grad=True)
    qprop_analytic(w, u, sigma, mu).sum().backward()
    torch.testing.assert_close(mu.grad, w[:, None, None] * u / sigma)


def test_u_statistics_are_unbiased_for_the_mean_gradients_inner_products():
    """g_k = mean + noise with noise far above the mean: the plain average of
    |g_k|^2 overstates |E g|^2 by the noise power, the U-statistic does not."""
    k, p = 400, 50
    mean = torch.zeros(3, p, dtype=torch.float64)
    mean[0, 0], mean[1, 0], mean[2, 1] = 1.0, 0.5, 1.0  # cos(0, 1) = 1, cos(0, 2) = 0
    noise = 3.0 * torch.randn(k, 3, p, generator=gen(6), dtype=torch.float64)
    gram = gram_matrix(mean + noise, chunk=7)
    flat = (mean + noise).reshape(k * 3, p)
    torch.testing.assert_close(gram.reshape(k * 3, k * 3), flat @ flat.T)
    dot, second = u_statistics(gram)
    out = jackknife(gram, ("a", "b", "c"))
    assert abs(float(dot[0, 0]) - 1) < 4 * out["a"]["mean_sq_se"] and float(second[0, 0]) > 400
    assert abs(out["b"]["cos_ref"] - 1) < 4 * out["b"]["cos_ref_se"]
    assert abs(out["b"]["ascent_ref"] - 0.5) < 4 * out["b"]["ascent_ref_se"]
    assert abs(out["c"]["ascent_ref"]) < 4 * out["c"]["ascent_ref_se"]


def test_summary_of_noise_free_gradients():
    g = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]] * 3, dtype=torch.float64)
    out = summary(*u_statistics(gram_matrix(g)), ("r", "x", "y"))
    assert out["x"]["cos_ref"] == pytest.approx(1) and out["x"]["ascent_ref"] == pytest.approx(2)
    assert out["y"]["cos_ref"] == pytest.approx(0) and out["r"]["snr"] == math.inf


@pytest.mark.parametrize("signal", [True, False])
def test_capacity_heads_find_an_action_signal_only_when_there_is_one(signal):
    """The action signal reads the actor's context (x's last columns), not
    the critic's state h: only the heads on x find it, through G or d."""
    n, prompts = 12000, 600
    h, context = torch.randn(n, 8, generator=gen(7)), torch.randn(n, 4, generator=gen(10))
    eps = torch.randn(n, 4, generator=gen(8))
    prompt = torch.arange(n) % prompts
    slope = 0.5 * context[:, 0] if signal else torch.zeros(n)
    g = 0.3 * h[:, 0] + slope * eps[:, 0] + 0.3 * torch.randn(n, generator=gen(9))
    d = torch.zeros(n, 4)
    d[:, 0] = slope
    d = d + 0.5 * torch.randn(n, 4, generator=gen(11))  # a per-sample derivative: u* plus noise
    features = {"h": h, "x": torch.cat([h, context], 1), "eps": eps, "g": g, "d": d}
    out = fit_capacity(features, prompt, seed=0, hidden=32, steps=2000, batch=1024, lr=3e-3)
    assert out["actions"]["test"] > 0 and out["prompts"]["test"] == 120
    # The Hermite head's 2k extra weights overfit a little on this sample.
    assert all(abs(out[f"action_r2_{q}"]) < 0.05 for q in ("q1_h", "q2_h"))
    assert all(abs(out[f"action_r2_{q}_within"]) < 0.05 for q in ("q1_h", "q2_h"))
    assert all(out[f"{key}_se"] > 0 for key in ("action_r2_q1_x", "action_r2_q1_x_within", "d_r2_u_x"))
    found = ("action_r2_q1_x", "action_r2_q2_x", "action_r2_qmlp_x", "action_r2_u_x_over_v_x",
             "action_r2_umlp_x_over_v_x")
    if signal:
        assert all(out[key] > 0.3 for key in found) and out["d_r2_u_x"] > 0.15 and abs(out["d_r2_u_h"]) < 0.02
        assert out["action_r2_q1_x_within"] > 0.3 and out["action_r2_q2_x_within"] > 0.3
    else:
        assert all(out[key] < 0.02 for key in found) and out["d_r2_u_x"] < 0.01


def test_causal_adjoint_is_the_total_derivative():
    """lam = (I - J^T)^-1 direct for a strictly causal (block lower-triangular) J."""
    w, k = 5, 3
    jac = torch.randn(w * k, w * k, generator=gen(12), dtype=torch.float64)
    jac = jac * (torch.arange(w).repeat_interleave(k)[:, None] > torch.arange(w).repeat_interleave(k)[None, :])
    direct = torch.randn(w * k, generator=gen(13), dtype=torch.float64)
    lam, change = causal_adjoint(direct, lambda x: jac.T @ x, w + 1)
    torch.testing.assert_close(lam, torch.linalg.solve(torch.eye(w * k, dtype=torch.float64) - jac.T, direct))
    assert change == 0
    _, short = causal_adjoint(direct, lambda x: jac.T @ x, w - 2)
    assert short > 0


def test_replay_places_the_actions_where_the_rollout_drew_them():
    from postraining.latent_jepa.env import Rollout

    b, p, a, k, think = 3, 7, 4, 2, 2
    prompt = torch.randn(b, p, k, generator=gen(14))
    latents = torch.randn(b, a, k, generator=gen(15))
    zeros = torch.zeros(b, a, k)
    ro = Rollout(None, prompt, torch.ones(b, p, dtype=torch.bool), latents, zeros, zeros, torch.zeros(b, a),
                 torch.ones(b, a, dtype=torch.bool), torch.zeros(b), [None] * b, 1, torch.ones(b, a, dtype=torch.bool),
                 think, torch.zeros(b, think, k), torch.zeros(b, think, k))
    actions = ro.actions()[0]
    torch.testing.assert_close(replay(ro, actions).actions()[0], actions)
    z = (2 * actions).requires_grad_(True)
    rz = replay(ro, z)
    torch.testing.assert_close(rz.actions()[0], 2 * actions)
    cols = think_columns(p, think)
    torch.testing.assert_close(rz.prompt_latents[:, :cols.start], prompt[:, :cols.start])
    torch.testing.assert_close(rz.prompt_latents[:, cols.stop:], prompt[:, cols.stop:])
    rz.prompt_latents.sum().backward()
    assert z.grad[:, :think].eq(1).all() and z.grad[:, think:].eq(0).all()


def synthetic_signal(prompts=3000, n=8, scale=1.0):
    """Rows whose return G = base + a_p . eps_0 + b . eps_1 + 0.3 eps_2[0]^2
    has the exact derivatives d (``scale`` times them for a wrong d), a
    prompt's rows sharing the first thought's u* = a_p; the critic's u_0 =
    a_p / 2 and its c = base."""
    k, width = 2, 3
    a = torch.randn(prompts, k, generator=gen(16)).repeat_interleave(n, 0)
    base = torch.rand(prompts, generator=gen(17)).repeat_interleave(n, 0)
    b = torch.tensor([0.4, -0.2])
    eps = torch.randn(prompts * n, width, k, generator=gen(18))
    g = base + (a * eps[:, 0]).sum(-1) + (b * eps[:, 1]).sum(-1) + 0.3 * eps[:, 2, 0].square()
    d = torch.zeros_like(eps)
    d[:, 0], d[:, 1], d[:, 2, 0] = a, b, 0.6 * eps[:, 2, 0]
    u = torch.zeros_like(eps)
    u[:, 0] = a / 2
    valid = torch.ones(prompts * n, width, dtype=torch.bool)
    think = torch.zeros_like(valid)
    think[:, :2] = True
    return scale * d, u, eps, g, base[:, None].expand(-1, width), valid, think, n


def test_stein_signal_measures_the_action_signal_and_checks_the_derivative():
    out = stein_signal(*synthetic_signal())
    assert out["stein_check"]["mean_z2"] < 2
    assert out["poincare"]["ratio"] < 1
    ft = out["first_thought"]
    var = 2 + 0.2 + 0.18  # E|a|^2 + |b|^2 + Var(0.3 eps^2)
    for name, value in (("ceiling_r2", 2 / var), ("critic_gain_r2", 0.75 * 2 / var), ("cos_u_ustar", 1.0)):
        assert abs(ft[name] - value) < max(4 * ft[f"{name}_se"], 0.02), name
    for region in ("all", "think", "answer"):
        r = out[region]
        assert abs(r["measured_gain"] - r["expected_gain"]) < 0.05 * max(abs(r["expected_gain"]), 0.2), region
    assert out["answer"]["u_sq"] == 0 and out["think"]["u_dot_d"] > 0
    check = out["stein_check"]
    assert abs(check["first_thought_slope"] - 1) < max(4 * check["first_thought_slope_se"], 0.02)
    assert check["mean_z2_zero_d"] > 10  # E[d] != 0 here: the check has power
    wrong = stein_signal(*synthetic_signal(scale=2.0))["stein_check"]
    assert wrong["mean_z2"] > 10
    assert abs(wrong["first_thought_slope"] - 0.5) < max(4 * wrong["first_thought_slope_se"], 0.02)


def test_pad_columns_marks_the_padding_invalid():
    a, b = torch.ones(2, 3, 4), torch.ones(1, 5, 4)
    out = pad_columns([a, b])
    assert out.shape == (3, 5, 4) and out[:2, 3:].eq(0).all() and out[2].eq(1).all()
    valid = pad_columns([torch.ones(2, 3, dtype=torch.bool), torch.ones(1, 5, dtype=torch.bool)], value=False)
    assert valid.dtype == torch.bool and valid.sum() == 11


def test_ratio_r2_jackknife_matches_the_spread_over_prompts():
    """R^2 of a model with a true 0.3 reduction: the jackknife SE matches
    the spread of the estimate over independent replications."""
    prompts, rows = 400, 5
    prompt = torch.arange(prompts).repeat_interleave(rows)
    estimates, ses = [], []
    for r in range(60):
        scale = torch.rand(prompts, generator=gen(100 + r)).repeat_interleave(rows) + 0.5  # within-prompt dependence
        den = scale * torch.randn(prompts * rows, generator=gen(200 + r)).square()
        num = 0.7 * scale * torch.randn(prompts * rows, generator=gen(300 + r)).square()
        point, se = ratio_r2(num, den, prompt)
        estimates.append(point)
        ses.append(se)
    spread = torch.tensor(estimates).std()
    assert abs(torch.tensor(estimates).mean() - 0.3) < 0.02
    assert 0.7 < torch.tensor(ses).mean() / spread < 1.4


def test_stein_signal_requires_a_groups_rows_to_share_the_first_state():
    d, u, *rest = synthetic_signal(prompts=50)
    u = u.clone()
    u[1, 0] += 1
    with pytest.raises(ValueError, match="first-thought"):
        stein_signal(d, u, *rest)


def test_summary_cos_is_nan_unless_both_mean_gradients_are_resolved():
    dot = torch.tensor([[-1.0, 0.5], [0.5, -2.0]], dtype=torch.float64)
    out = summary(dot, torch.ones(2, 2, dtype=torch.float64) * 10, ("r", "x"))
    assert math.isnan(out["x"]["cos_ref"]) and math.isnan(out["r"]["cos_ref"])


def test_warmup_batches_are_the_plan_batches_before_the_joint_iterations():
    assert warmup_batches({"iter": 5}, 64) == 0
    assert warmup_batches({"iter": 5, "warmup": {"budget": 0.0, "seconds": 0.0, "updates": 0, "done": True}}, 64) == 0
    assert warmup_batches({"iter": 0, "warmup": {"budget": 720.0, "updates": 300, "done": False}}, 64) == 300
    record = {"budget": 720.0, "updates": 6827, "batches": 6827, "joint_first_plan_position": 6827 * 64, "done": True}
    assert warmup_batches({"iter": 0, "warmup": record}, 64) == 6827
    with pytest.raises(SystemExit, match="plan cursor"):
        warmup_batches({"iter": 0, "warmup": record | {"joint_first_plan_position": 0}}, 64)


def test_gradient_summary_reports_one_batchs_snr_from_block_means():
    """Block means of m batches: their SNR is m times one batch's."""
    k, m, p = 40, 4, 20
    mean = torch.zeros(len(CREDITS), p, dtype=torch.float64)
    mean[:, 0] = 1.0
    batches = mean + 0.5 * torch.randn(k * m, len(CREDITS), p, generator=gen(400), dtype=torch.float64)
    one = gradient_summary(batches, 1)["return"]
    blocked = gradient_summary(batches.view(k, m, len(CREDITS), p).mean(1), m)["return"]
    expected = 1 / (p * 0.25)  # |E g|^2 / tr Var
    for out in (one, blocked):
        assert abs(out["snr_batch"] - expected) < 4 * out["snr_batch_se"], out
    assert blocked["snr"] == pytest.approx(m * blocked["snr_batch"])


def test_stein_check_reads_only_columns_with_enough_rows():
    """A ragged capture (one small batch with longer answers, padded invalid
    elsewhere) leaves out the sparse columns, whose t^2 has no finite mean."""
    d, u, eps, g, c, valid, think, n = synthetic_signal(prompts=400)
    extra = synthetic_signal(prompts=1)
    wide = [torch.cat([x, x[:, :3]], 1) for x in extra[:3]]  # 3 rows run 3 more columns
    wide_valid = torch.zeros(n, 6, dtype=torch.bool)
    wide_valid[:, :3], wide_valid[:3, 3:] = True, True
    parts = [pad_columns([a, b]) for a, b in zip((d, u, eps), wide)]
    out = stein_signal(*parts, torch.cat([g, extra[3]]), pad_columns([c, torch.cat([extra[4]] * 2, 1)]),
                       pad_columns([valid, wide_valid], value=False),
                       pad_columns([think, torch.cat([extra[6], extra[6]], 1)], value=False), n)
    assert out["stein_check"]["columns"] == 3 and out["stein_check"]["mean_z2"] < 2
