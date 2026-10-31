"""Counterfactual thought baseline (``maxrl.crossed_maxrl_coefficients``, ``crossed_probe.py``):
an exact identity on a finite policy, by enumerating every outcome of three rows, and the crossed
rerun's noise contract.

Each row draws a thought X ~ Bern(sigmoid(theta)) and an answer Y = 1[U < sigmoid(phi + .8 X)] from
its own uniform U (its answer noise), with q = sigmoid(delta + .7 X - 1.1 Y + .9 X Y). Row i's
baseline is q at the next row's thought with row i's U."""

from __future__ import annotations

import itertools

import pytest
import torch

from postraining.latent_jepa.maxrl import cross_rows, crossed_maxrl_coefficients, maxrl_coefficients
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model
from postraining.tests.test_latent_jepa_think_rl import envs, varied_std  # noqa: F401 (fixture)

N = 3


def toy(theta, phi, delta):
    px = torch.sigmoid(theta)
    v = torch.sigmoid(phi + torch.tensor([0.0, 0.8], dtype=torch.float64))
    x, y = torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([0.0, 1.0], dtype=torch.float64)
    q = torch.sigmoid(delta + 0.7 * x[:, None] - 1.1 * y[None, :] + 0.9 * x[:, None] * y[None, :])
    return px, v, q


def expected(theta, phi, delta, estimator):
    """E of the mean-over-N (thought, answer, decoder) estimate, over all 2^N thoughts and 3^N
    answer-noise cells (the U intervals cut at the two thresholds)."""
    px, v, q = toy(theta, phi, delta)
    lo, hi = v.min(), v.max()
    cells = torch.stack([lo, hi - lo, 1 - hi])  # below both, between, above both
    y_at = torch.tensor([[1, 1], [int(v[0] > v[1]), int(v[1] > v[0])], [0, 0]])
    total = torch.zeros(3, dtype=torch.float64)
    for xs in itertools.product((0, 1), repeat=N):
        for us in itertools.product((0, 1, 2), repeat=N):
            prob = torch.tensor(1.0, dtype=torch.float64)
            for x, u in zip(xs, us):
                prob = prob * (px if x else 1 - px) * cells[u]
            ys = [int(y_at[u, x]) for x, u in zip(xs, us)]
            q_i = torch.stack([q[x, y] for x, y in zip(xs, ys)])
            own = torch.stack([q[xs[i], int(y_at[us[(i + 1) % N], xs[i]])] for i in range(N)])
            cross = torch.stack([q[xs[(i + 1) % N], int(y_at[us[i], xs[(i + 1) % N]])] for i in range(N)])
            thought, answer, decoder = estimator(q_i, cross, own)
            s_theta = torch.stack([x - px for x in xs])
            s_phi = torch.stack([y - v[x] for x, y in zip(xs, ys)])
            d_delta = q_i * (1 - q_i)
            total = total + prob * torch.stack([(thought * s_theta).sum(), (answer * s_phi).sum(),
                                                (decoder * d_delta).sum()]) / N
    return total


def exact_gradient(theta, phi, delta):
    leaves = [x.clone().requires_grad_(True) for x in (theta, phi, delta)]
    px, v, q = toy(*leaves)
    p = (1 - px) * ((1 - v[0]) * q[0, 0] + v[0] * q[0, 1]) + px * ((1 - v[1]) * q[1, 0] + v[1] * q[1, 1])
    return torch.stack(torch.autograd.grad(-(1 - p) - (1 - p) ** 2 / 2, leaves))


def production(q, cross, own):
    co = crossed_maxrl_coefficients(q, cross, N)
    return N * co.thought, N * co.answer, N * co.decoder


def control(q, cross, own):
    co = maxrl_coefficients(q, N)
    return N * co.actor, N * co.actor, N * co.decoder


def mutant(kind):
    def estimator(q, cross, own):
        co = maxrl_coefficients(q, N)
        w, m = N * co.decoder, co.level
        if kind == "own_thought":  # the baseline reads the row's own thought
            return w * (q - own), w * (q - m), w
        if kind == "own_weight":  # the weight reads the row's own q
            return w * (1 + q) * (q - cross), w * (q - m), w
        if kind == "answer_crossed":  # the baseline reads the answer noise the answer score reads
            return w * (q - cross), w * (q - cross), w
        raise ValueError(kind)
    return estimator


@pytest.mark.parametrize("theta,phi,delta", [(0.3, -0.4, -0.2), (-1.1, 0.7, 0.5)])
def test_crossed_estimator_is_unbiased_for_j_n_minus_1(theta, phi, delta):
    t, f, d = (torch.tensor(a, dtype=torch.float64) for a in (theta, phi, delta))
    exact = exact_gradient(t, f, d)
    torch.testing.assert_close(expected(t, f, d, control), exact, rtol=0, atol=1e-12)
    torch.testing.assert_close(expected(t, f, d, production), exact, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind,component", [("own_thought", 0), ("own_weight", 0), ("answer_crossed", 1)])
def test_mutants_break_the_component_they_touch(kind, component):
    t, f, d = (torch.tensor(a, dtype=torch.float64) for a in (0.3, -0.4, -0.2))
    gap = (expected(t, f, d, mutant(kind)) - exact_gradient(t, f, d)).abs()
    assert gap[component] > 1e-4, gap
    untouched = [c for c in range(3) if c != component]
    assert gap[untouched].max() < 1e-12, gap


def test_crossed_coefficients_keep_maxrl_on_answer_and_decoder():
    q, b = torch.rand(32, dtype=torch.float64), torch.rand(32, dtype=torch.float64)
    co, plain = crossed_maxrl_coefficients(q, b, 16), maxrl_coefficients(q, 16)
    assert torch.equal(co.answer, plain.actor) and torch.equal(co.decoder, plain.decoder)
    torch.testing.assert_close(co.thought, plain.decoder * (q - b))


def test_cross_rows_stays_within_the_group_and_moves_every_row():
    x = torch.arange(12)
    out = cross_rows(x, 4)
    assert out.tolist() == [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8]
    assert (out != x).all()
    pairs = cross_rows(torch.arange(24).view(12, 2), 4)
    assert pairs[0].tolist() == [2, 3] and pairs[3].tolist() == [0, 1]
    with pytest.raises(ValueError):
        cross_rows(x, 1)


def test_crossed_rerun_keeps_each_rows_answer_noise_after_the_next_rows_thoughts(envs):
    """The probe's rerun: same seed, thoughts forced to the next row's. Every answer draw is the
    first run's; the answer actions differ only because the thoughts do."""
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    first = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=4)
    actions, _, noise, valid = first.actions()
    k = first.think
    crossed = cross_rows(actions[:, :k], 4)
    rerun = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=4, think_forced=crossed,
                        think_override=torch.ones(k, dtype=torch.bool))
    r_actions, _, r_noise, r_valid = rerun.actions()
    assert torch.equal(r_actions[:, :k], crossed)
    # A row free to end at its own token: answers end where they end, so compare the steps both ran.
    both = valid[:, k:] & r_valid[:, k:]
    assert both[:, 0].all()
    assert torch.equal(r_noise[:, k:][both], noise[:, k:][both])
    assert (r_actions[:, k][both[:, 0]] != actions[:, k][both[:, 0]]).any(-1).any()


def test_probe_verdict_and_exact_decoder():
    from postraining.latent_jepa.crossed_probe import NAMES, contrasts, verdict
    from postraining.latent_jepa.q_credit_probe import gram_matrix

    g = torch.Generator().manual_seed(3)
    shared = torch.randn(24, 4000, generator=g, dtype=torch.float64)
    stack = torch.stack([shared + 0.05, 0.6 * shared + 0.05, shared, 0.3 * shared, 0.2 * shared], 1)
    assert stack.shape[1] == len(NAMES)
    point = contrasts(gram_matrix(stack))
    assert abs(point["crossed"]["noise_ratio"] - 0.36) < 1e-6
    # Identical estimators (the decoder's) are no bias, not 0 / 0.
    same = contrasts(gram_matrix(torch.stack([shared, shared, shared, shared, shared], 1)))
    assert same["crossed"]["bias_z"] == 0.0 and same["crossed"]["noise_ratio"] == 1.0

    def entry(ratio, se, z=0.0):
        return {"noise_ratio": ratio, "noise_ratio_se": se, "bias_z": z}

    def result(actor, z=0.0, decoder=(1.0, 0.0)):
        return {"checkpoint": "x", "contrast": {"actor": {"crossed": entry(*actor, z)},
                                                "decoder": {"crossed": entry(*decoder)}}}

    assert verdict([result((0.6, 0.05)), result((0.6, 0.05))])["train_crossed_vs_maxrl"]
    assert not verdict([result((0.6, 0.05)), result((0.7, 0.01))])["train_crossed_vs_maxrl"]
    assert not verdict([result((0.6, 0.15))])["train_crossed_vs_maxrl"]
    assert not verdict([result((0.6, 0.05), z=4.0)])["train_crossed_vs_maxrl"]
    assert not verdict([result((0.6, 0.05), z=float("nan"))])["train_crossed_vs_maxrl"]
    assert not verdict([result((0.6, 0.05), decoder=(1.5, 0.1))])["train_crossed_vs_maxrl"]


def test_parse_args_thought_baseline_contract():
    from postraining.latent_jepa.rl import parse_args

    base = ["--run-dir", "x", "--pretrain", "y", "--arm", "latent", "--estimator", "score", "--objective", "maxrl",
            "--baseline", "group", "--reward", "marginal", "--think-slots", "2", "--group", "4", "--plan-size", "64",
            "--prompts", "4"]
    assert parse_args(base + ["--thought-baseline", "crossed"]).thought_baseline == "crossed"
    assert parse_args(base).thought_baseline == "level"
    for bad in (["--think-slots", "0"], ["--baseline", "q"], ["--pairing", "crn"], ["--reward", "exact"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad + ["--thought-baseline", "crossed"])


def test_trainer_rerun_fails_closed_on_another_stream(envs, monkeypatch):
    from postraining.latent_jepa.rl import crossed_rerun

    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    lattice = env.answer_lattice(PROMPTS, 4, torch.device("cpu"))
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=4, horizon=lattice.horizon)
    baseline = crossed_rerun(env, model, decoder, std, PROMPTS, ro, lattice, 5, 4, torch.device("cpu"))
    assert baseline.dtype == torch.float64 and baseline.shape == (ro.valid.shape[0],)
    with pytest.raises(RuntimeError):
        crossed_rerun(env, model, decoder, std, PROMPTS, ro, lattice, 6, 4, torch.device("cpu"))
