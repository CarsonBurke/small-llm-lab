"""Paired MaxRL (``maxrl.paired_maxrl_coefficients``, ``rl.py --pairing``):
exact identities on a finite policy, by enumerating every outcome of every
block, and the paired sampler's noise contract.

The finite policy has one thought z ~ Cat(softmax(theta_t)), one answer
a ~ Cat(softmax(theta_a[z])) and a decoder q(z, a) = sigmoid(phi[z, a]).
Answers are drawn by inverse CDF from a uniform u: common random numbers
(``crn``) give the pair one u, the comonotone coupling, which is how a
shared Gaussian draw couples mu_A + sigma_A eps and mu_B + sigma_B eps;
``iid`` gives each row its own. Each row is marginally the policy either
way."""

from __future__ import annotations

import itertools

import pytest
import torch

from postraining.latent_jepa.maxrl import (maxrl_coefficients, maxrl_objective, paired_maxrl_coefficients)
from postraining.latent_jepa.rl import latent_policy, paired_advantage, parse_args
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model
from postraining.latent_jepa.text import episode_rollout
from postraining.tests.test_latent_jepa_think_rl import K, envs, varied_std  # noqa: F401 (fixture)

Z, A = 3, 3  # thought and answer support sizes


def policy(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return {"theta_t": torch.randn(Z, generator=g, dtype=torch.float64),
            "theta_a": torch.randn(Z, A, generator=g, dtype=torch.float64),
            "phi": torch.randn(Z, A, generator=g, dtype=torch.float64) * 1.5}


def flat(params) -> torch.Tensor:
    return torch.cat([params["theta_t"].reshape(-1), params["theta_a"].reshape(-1), params["phi"].reshape(-1)])


def block_law(params, coupling: str) -> torch.Tensor:
    """(Z, A, Z, A) the probability of a block's (z_A, a_A, z_B, a_B)."""
    pz = params["theta_t"].softmax(-1)
    pa = params["theta_a"].softmax(-1)  # (Z, A)
    if coupling == "iid":
        row = pz[:, None] * pa
        return row[:, :, None, None] * row[None, None]
    # One shared uniform: a_A = i and a_B = j on the overlap of their CDF intervals.
    upper = pa.cumsum(-1)
    lower = upper - pa
    lo = torch.maximum(lower[:, :, None, None], lower[None, None])
    hi = torch.minimum(upper[:, :, None, None], upper[None, None])
    overlap = (hi - lo).clamp(min=0)  # (zA, aA, zB, aB)
    return pz[:, None, None, None] * pz[None, None, :, None] * overlap


def features(params):
    """(Z, A, P) per (z, a): the thought score, the answer score and grad q, over the flat parameters."""
    n_t, n_a = Z, Z * A
    total = n_t + 2 * n_a
    pz = params["theta_t"].softmax(-1)
    pa = params["theta_a"].softmax(-1)
    q = params["phi"].sigmoid()
    think, answer, dec = (torch.zeros(Z, A, total, dtype=torch.float64) for _ in range(3))
    for z, a in itertools.product(range(Z), range(A)):
        think[z, a, :n_t] = torch.eye(Z, dtype=torch.float64)[z] - pz
        answer[z, a, n_t + z * A:n_t + (z + 1) * A] = torch.eye(A, dtype=torch.float64)[a] - pa[z]
        dec[z, a, n_t + n_a + z * A + a] = q[z, a] * (1 - q[z, a])
    return think, answer, dec, q


def enumerate_blocks(params, coupling: str, blocks: int):
    """Every joint outcome of ``blocks`` independent blocks: (O,) probabilities and (O, 2M) row indices z, a."""
    law = block_law(params, coupling).reshape(-1)  # (Z A Z A,)
    outcomes = torch.cartesian_prod(*[torch.arange(law.numel())] * blocks) if blocks > 1 else \
        torch.arange(law.numel())[:, None]
    prob = law[outcomes].prod(-1)
    za, aa, zb, ab = (torch.stack(torch.unravel_index(outcomes, (Z, A, Z, A)), -1)
                      .unbind(-1))
    # Rows 2b, 2b + 1 are block b's A and B.
    z = torch.stack([za, zb], -1).reshape(len(prob), -1)
    a = torch.stack([aa, ab], -1).reshape(len(prob), -1)
    return prob, z, a


def expected_estimate(params, coupling: str, pairing: str, blocks: int, answer_partner: bool = False):
    """E over every outcome of sum_i thought_i S_i^think + answer_i S_i^answer + decoder_i grad q_i."""
    think, answer, dec, q = features(params)
    prob, z, a = enumerate_blocks(params, coupling, blocks)
    n = 2 * blocks
    qs = q[z, a]  # (O, N)
    co = paired_maxrl_coefficients(qs.reshape(-1), n, pairing)
    tc, ac, dc = (x.view(-1, n) for x in (co.thought, co.answer, co.decoder))
    if answer_partner:
        # The invalid variant: the partner as the answer score's baseline.
        ac = dc * (qs - qs.view(-1, blocks, 2).flip(-1).reshape(-1, n))
    cell = (z * A + a).reshape(-1)

    def weight(coef):
        # Each (z, a) cell's total probability-weighted coefficient over every outcome and row.
        return torch.zeros(Z * A, dtype=torch.float64).index_add_(0, cell, (prob[:, None] * coef).reshape(-1))

    return sum(weight(coef) @ feat.reshape(Z * A, -1) for coef, feat in ((tc, think), (ac, answer), (dc, dec)))


def success(params) -> torch.Tensor:
    return (params["theta_t"].softmax(-1)[:, None] * params["theta_a"].softmax(-1) * params["phi"].sigmoid()).sum()


def exact_gradient(params, blocks: int) -> torch.Tensor:
    """grad of F_M(p, ..., p) = J_{M-1}(p) up to a constant, by autograd through p(theta)."""
    leaves = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    objective = maxrl_objective(success(leaves).expand(blocks), blocks).sum()
    grads = torch.autograd.grad(objective, [leaves["theta_t"], leaves["theta_a"], leaves["phi"]])
    return torch.cat([g.reshape(-1) for g in grads])


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("coupling", ["crn", "iid"])
def test_block_law_keeps_each_row_a_policy_draw(blocks, coupling):
    params = policy(1)
    law = block_law(params, coupling)
    row = params["theta_t"].softmax(-1)[:, None] * params["theta_a"].softmax(-1)
    torch.testing.assert_close(law.sum((2, 3)), row, rtol=0, atol=1e-14)
    torch.testing.assert_close(law.sum((0, 1)), row, rtol=0, atol=1e-14)
    if coupling == "crn":
        # The coupling is real: the answers agree more often than independent draws would.
        same = sum(law[za, a, zb, a].sum() for a in range(A) for za in range(Z) for zb in range(Z))
        assert same > (row.sum(0).square()).sum() + 0.05


@pytest.mark.parametrize("blocks", [2, 3])
def test_block_mean_objective_is_f_m_at_p(blocks):
    """E F_M(qbar) = F_M(p, ..., p): the target is J_{M-1}, by multilinearity and block independence,
    under either coupling."""
    params = policy(2)
    p = success(params)
    for coupling in ("crn", "iid"):
        prob, z, a = enumerate_blocks(params, coupling, blocks)
        qbar = params["phi"].sigmoid()[z, a].view(len(prob), blocks, 2).mean(-1)
        expected = (prob * maxrl_objective(qbar.reshape(-1), blocks)).sum()
        torch.testing.assert_close(expected, maxrl_objective(p.expand(blocks), blocks)[0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("coupling,pairing", [("crn", "crn"), ("iid", "iid"), ("iid", "iid_level"),
                                              ("crn", "iid_level")])
def test_paired_estimator_is_unbiased_for_j_m_minus_1(blocks, coupling, pairing):
    """Every pairing's expected update equals the exact gradient of J_{M-1}(p) (via F_M at p), under
    its coupling; the level baseline is valid under either coupling."""
    for seed in (3, 4):
        params = policy(seed)
        torch.testing.assert_close(expected_estimate(params, coupling, pairing, blocks), exact_gradient(params, blocks),
                                   rtol=0, atol=1e-12)


def test_exact_gradient_matches_finite_differences():
    params = policy(5)
    x = flat(params)
    grad = exact_gradient(params, 3)

    def f(v):
        theta_t, theta_a, phi = v[:Z], v[Z:Z + Z * A].view(Z, A), v[Z + Z * A:].view(Z, A)
        p = success({"theta_t": theta_t, "theta_a": theta_a, "phi": phi})
        return float(maxrl_objective(p.expand(3), 3)[0])

    h = 1e-6
    numeric = torch.tensor([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in torch.eye(len(x), dtype=torch.float64)],
                           dtype=torch.float64)
    torch.testing.assert_close(grad, numeric, rtol=0, atol=1e-8)


def test_partner_baseline_on_the_answer_is_biased_under_crn():
    """The negative control: with a shared answer draw, the partner's q reads row i's answer noise, so
    it is no baseline for row i's answer score (it is under independent rows)."""
    params = policy(6)
    exact = exact_gradient(params, 2)
    biased = expected_estimate(params, "crn", "crn", 2, answer_partner=True)
    assert (biased - exact).abs().max() > 1e-3
    torch.testing.assert_close(expected_estimate(params, "iid", "iid", 2, answer_partner=True), exact,
                               rtol=0, atol=1e-12)


def test_paired_coefficients_against_hand_computation():
    q = torch.tensor([0.9, 0.1, 0.4, 0.4, 0.0, 1.0, 0.25, 0.75], dtype=torch.float64)
    co = paired_maxrl_coefficients(q, 8, "crn")
    block = maxrl_coefficients(q.view(-1, 2).mean(-1), 4)
    c, m = block.decoder.repeat_interleave(2), block.level.repeat_interleave(2)
    partner = q.view(-1, 2).flip(-1).reshape(-1)
    torch.testing.assert_close(co.decoder, c / 2)
    torch.testing.assert_close(co.answer, c / 2 * (q - m))
    torch.testing.assert_close(co.thought, c / 2 * (q - partner))
    level = paired_maxrl_coefficients(q, 8, "iid_level")
    torch.testing.assert_close(level.thought, level.answer)
    # The pair's thought term is antisymmetric: (c_b / 2)(q_A - q_B)(S_A - S_B).
    torch.testing.assert_close(co.thought.view(-1, 2).sum(-1), torch.zeros(4, dtype=torch.float64))
    # The pair's coefficients sum to the block's MaxRL coefficient c_b (qbar_b - m_b).
    torch.testing.assert_close(co.answer.view(-1, 2).sum(-1), block.actor * 1.0)
    # Own-block exclusion: c_b and m_b do not move with block b's own rows.
    moved = q.clone()
    moved[:2] = torch.tensor([0.3, 0.6], dtype=torch.float64)
    other = paired_maxrl_coefficients(moved, 8, "crn")
    torch.testing.assert_close(other.decoder[:2], co.decoder[:2])
    torch.testing.assert_close(other.level[:2], co.level[:2])


def test_paired_coefficients_reject_bad_groups():
    q = torch.rand(12, dtype=torch.float64)
    for group in (2, 3, 6 + 1):
        with pytest.raises(ValueError):
            paired_maxrl_coefficients(q[:group * (12 // group)], group, "crn")
    with pytest.raises(ValueError):
        paired_maxrl_coefficients(q, 4, "antithetic")


def test_paired_advantage_layout():
    q = torch.rand(16, dtype=torch.float64)
    co = paired_maxrl_coefficients(q, 8, "crn")
    advantage, weight = paired_advantage(co, 8, 3, 7)
    assert advantage.shape == (16, 7) and advantage.dtype == torch.float32
    torch.testing.assert_close(advantage[:, :3], (8 * co.thought).float()[:, None].expand(-1, 3))
    torch.testing.assert_close(advantage[:, 3:], (8 * co.answer).float()[:, None].expand(-1, 4))
    torch.testing.assert_close(weight, (8 * co.decoder).float())


def test_parse_args_pairing_contract():
    base = ["--run-dir", "x", "--pretrain", "p", "--arm", "latent", "--estimator", "score", "--objective", "maxrl",
            "--baseline", "group", "--think-slots", "8", "--group", "16"]
    for pairing in ("crn", "iid", "iid_level"):
        assert parse_args(base + ["--pairing", pairing]).pairing == pairing
    assert parse_args(base).pairing == "off"
    for bad in (["--group", "15"], ["--think-slots", "0"], ["--baseline", "q"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad + ["--pairing", "crn"])


def test_paired_rollout_shares_answer_noise_only(envs):
    """``answer_pairs``: rows 2b, 2b + 1 of each prompt take one answer draw per step and their own
    thoughts; every action is still mu + sigma * eps of its own replayed state."""
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(7), group=4, answer_pairs=True)
    actions, means, noise, valid = ro.actions()
    k = ro.think
    assert torch.equal(noise[0::2, k:], noise[1::2, k:])
    assert (noise[0::2, :k] != noise[1::2, :k]).any(-1).all()
    # Pairs are within a prompt, and distinct pairs draw distinct answer noise.
    assert (noise[0::4, k] != noise[2::4, k]).any(-1).all()
    with torch.no_grad():
        mu, sigma = latent_policy(model, std, ro)
    torch.testing.assert_close(mu[valid], means[valid], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actions[valid], (mu + sigma * noise)[valid], atol=1e-5, rtol=1e-5)
    # Different thoughts, so the pair's answer actions differ even on the shared draw.
    assert (actions[0::2, k] != actions[1::2, k]).any(-1).all()


def test_paired_rollout_thoughts_match_the_independent_run(envs):
    """The thought draws come first on the stream, so a paired run's thoughts are the independent
    run's, draw for draw; only the answer draws differ."""
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    plain = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=4)
    paired = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=4, answer_pairs=True)
    k = plain.think
    torch.testing.assert_close(paired.actions()[0][:, :k], plain.actions()[0][:, :k], rtol=0, atol=0)


def test_paired_rollout_rejects_what_it_cannot_pair(envs):
    plain_env, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    with pytest.raises(ValueError):
        env.rollout(model, decoder, PROMPTS, std=std, generator=gen(9), group=3, answer_pairs=True)
    with pytest.raises(ValueError):  # no free thoughts: the pair would be one trajectory twice
        plain_env.rollout(model, decoder, PROMPTS, std=std, generator=gen(9), group=4, answer_pairs=True)
    with pytest.raises(ValueError):  # no noise
        env.rollout(model, decoder, PROMPTS, generator=gen(9), group=4, answer_pairs=True)
    with pytest.raises(ValueError):  # a noise_at diagnostic
        episode_rollout(model, decoder, PROMPTS, slots=K, std=std, generator=gen(9), group=4, think=True,
                        noise_at="decode", answer_pairs=True)
    horizon = torch.tensor([3, 4, 3, 3] * len(PROMPTS))
    with pytest.raises(ValueError, match="shares its horizon"):
        env.rollout(model, decoder, PROMPTS, std=std, generator=gen(9), group=4, answer_pairs=True, horizon=horizon)


def synthetic_gram(noise: dict[str, float], blocks: int = 24, dim: int = 4000, bias: str | None = None):
    """Block means of Gaussian gradients around one mean, each estimator with its own noise scale."""
    from postraining.latent_jepa.paired_probe import NAMES
    from postraining.latent_jepa.q_credit_probe import gram_matrix

    g = torch.Generator().manual_seed(11)
    mean = torch.randn(dim, generator=g, dtype=torch.float64) * 0.05
    stack = torch.zeros(blocks, len(NAMES), dim, dtype=torch.float64)
    for e, name in enumerate(NAMES):
        shift = 0.15 * torch.randn(dim, generator=torch.Generator().manual_seed(12), dtype=torch.float64) \
            if name == bias else 0.0
        stack[:, e] = mean + shift + noise.get(name.split(":")[0], 1.0) * torch.randn(blocks, dim, generator=g,
                                                                                      dtype=torch.float64)
    return gram_matrix(stack)


def test_probe_contrasts_recover_noise_ratios_and_flag_bias():
    from postraining.latent_jepa.paired_probe import contrasts

    point = contrasts(synthetic_gram({"crn": 0.6, "crn_level": 1.0, "iid": 0.9}))
    assert abs(point["crn"]["noise_ratio"] - 0.36) < 0.03 and point["crn"]["noise_ratio_se"] < 0.03
    assert abs(point["iid"]["noise_ratio"] - 0.81) < 0.05
    assert all(abs(point[name]["bias_z"]) < 3 for name in ("crn", "crn_level", "iid"))
    # Independent noises: the partner/level mix is (V_l crn + V_p crn_level) / (V_p + V_l), lambda V_l / (V_p + V_l).
    mix = point["crn_mix"]
    assert abs(mix["lambda"] - 1 / 1.36) < 0.05 and abs(mix["noise_ratio"] - 0.36 / 1.36) < 0.03
    flagged = contrasts(synthetic_gram({"crn": 0.6}, bias="crn"))
    assert flagged["crn"]["bias_z"] > 3


def test_probe_verdict_reads_each_group_at_every_checkpoint():
    from postraining.latent_jepa.paired_probe import verdict

    def entry(ratio, se, z=0.0):
        return {"noise_ratio": ratio, "noise_ratio_se": se, "bias_z": z}

    def result(actor, decoder=(1.0, 0.1), z=0.0):
        groups = {"actor": entry(*actor, z), "encoder": entry(0.9, 0.1), "decoder": entry(*decoder), "std": entry(1, .1)}
        return {"checkpoint": "x", "contrast": {g: {"crn": e, "crn_level": entry(1, .1), "iid": entry(1, .1)}
                                                for g, e in groups.items()}}

    assert verdict([result((0.6, 0.05)), result((0.7, 0.1))])["train_crn_vs_iid_level"]
    assert not verdict([result((0.6, 0.05)), result((0.85, 0.01))])["train_crn_vs_iid_level"]
    assert not verdict([result((0.6, 0.05)), result((0.75, 0.15))])["train_crn_vs_iid_level"]
    # A quieter actor does not excuse a significantly noisier decoder.
    noisy = verdict([result((0.5, 0.05), decoder=(1.8, 0.2))])
    assert noisy["crn_noisier"] and not noisy["train_crn_vs_iid_level"]
    assert not verdict([result((0.6, 0.05), z=4.0)])["train_crn_vs_iid_level"]
    assert not verdict([result((0.6, 0.05), z=float("nan"))])["train_crn_vs_iid_level"]


def test_probe_coefficients_are_the_training_paths():
    from postraining.latent_jepa.paired_probe import TOTALS, coefficients

    q_iid, q_crn = torch.rand(32, dtype=torch.float64), torch.rand(32, dtype=torch.float64)
    co = coefficients(q_iid, q_crn, 16)
    assert set(co) == set(TOTALS)
    advantage, weight = paired_advantage(paired_maxrl_coefficients(q_crn, 16, "crn"), 16, 2, 5)
    torch.testing.assert_close(co["crn"][1], advantage[:, 0])
    torch.testing.assert_close(co["crn"][2], advantage[:, 2])
    torch.testing.assert_close(co["crn"][3], weight)
    assert co["crn"][0] == co["crn_level"][0] == "crn" and co["iid_level"][0] == co["j15"][0] == "iid"
    full = maxrl_coefficients(q_iid, 16)
    torch.testing.assert_close(co["j15"][1], (16 * full.actor).float())


# Root's finite identity (2026-10-29 derivation review): 3 blocks; thought X ~ Bern(sigmoid theta);
# answer Y = 1[U < sigmoid(phi + .8 X)] with the pair's U shared; q = sigmoid(delta + .7 X - 1.1 Y + .9 X Y).
# In the training path's mean-over-N convention the expected update is grad J_2(p),
# J_2(p) = -(1 - p) - (1 - p)^2 / 2, per parameter: theta (thought), phi (answer), delta (decoder).


def bern_toy(theta, phi, delta):
    px = torch.sigmoid(theta)
    v = torch.stack([torch.sigmoid(phi), torch.sigmoid(phi + 0.8)])  # P(Y = 1 | X = 0, 1)
    q = torch.stack([torch.stack([torch.sigmoid(delta + 0.7 * x - 1.1 * y + 0.9 * x * y) for y in (0, 1)])
                     for x in (0, 1)])  # q[x, y]
    return px, v, q


def bern_block_law(px, v):
    """(xA, yA, xB, yB) probabilities: thoughts independent, one shared U for the answers."""
    pxs = torch.stack([1 - px, px])
    law = torch.zeros(2, 2, 2, 2, dtype=torch.float64)
    for xa, xb in itertools.product((0, 1), (0, 1)):
        va, vb = v[xa], v[xb]
        joint = {(1, 1): torch.minimum(va, vb), (1, 0): (va - vb).clamp(min=0), (0, 1): (vb - va).clamp(min=0),
                 (0, 0): 1 - torch.maximum(va, vb)}
        for (ya, yb), p in joint.items():
            law[xa, ya, xb, yb] = pxs[xa] * pxs[xb] * p
    return law


def bern_expected(theta, phi, delta, coefficients):
    """E[(1/N) sum_i adv_i S_i + w_i grad q_i] per parameter (theta, phi, delta), 3 blocks enumerated,
    with ``coefficients(q) -> (thought, answer, decoder)`` the (B,) mean-over-N advantages."""
    px, v, q = bern_toy(theta, phi, delta)
    law = bern_block_law(px, v).reshape(-1)
    cells = torch.tensor(list(itertools.product((0, 1), repeat=4)))  # (16, 4) xA yA xB yB
    outcomes = torch.cartesian_prod(*[torch.arange(16)] * 3)
    prob = law[outcomes].prod(-1)
    rows = cells[outcomes].view(len(prob), 6, 2)  # rows 2b, 2b + 1 per block
    x, y = rows[..., 0], rows[..., 1]
    qs = q[x, y]
    thought, answer, decoder = (t.double().view(len(prob), 6) for t in coefficients(qs.reshape(-1)))
    # Scores: d/dtheta log Bern(x; sigmoid theta) = x - px; d/dphi log Bern(y; sigmoid(phi + .8 x)) = y - v[x];
    # d q / d delta = q (1 - q).
    s_theta, s_phi, d_delta = x - px, y - v[x], qs * (1 - qs)
    n = 6
    return torch.stack([(prob[:, None] * thought * s_theta).sum() / n, (prob[:, None] * answer * s_phi).sum() / n,
                        (prob[:, None] * decoder * d_delta).sum() / n])


def bern_j2_gradient(theta, phi, delta, h=1e-6):
    def j2(t, f, d):
        px, v, q = bern_toy(torch.tensor(t, dtype=torch.float64), torch.tensor(f, dtype=torch.float64),
                            torch.tensor(d, dtype=torch.float64))
        p = ((1 - px) * ((1 - v[0]) * q[0, 0] + v[0] * q[0, 1]) + px * ((1 - v[1]) * q[1, 0] + v[1] * q[1, 1]))
        return float(-(1 - p) - (1 - p) ** 2 / 2)

    x = (theta, phi, delta)
    return torch.tensor([(j2(*[a + h * (i == j) for j, a in enumerate(x)])
                          - j2(*[a - h * (i == j) for j, a in enumerate(x)])) / (2 * h) for i in range(3)],
                        dtype=torch.float64)


def production(pairing="crn", trained=False):
    """The mean-over-N coefficients: N times ``paired_maxrl_coefficients``' in float64, or (``trained``)
    the float32 tensors the trainer reads (``paired_advantage``)."""
    def coefficients(q):
        co = paired_maxrl_coefficients(q, 6, pairing)
        if not trained:
            return 6 * co.thought, 6 * co.answer, 6 * co.decoder
        advantage, weight = paired_advantage(co, 6, 1, 2)
        return advantage[:, 0], advantage[:, 1], weight
    return coefficients


def bern_mutant(kind):
    """The review's mutants, each in the mean-over-N convention (w = M c_b)."""
    def coefficients(q):
        pair = q.view(-1, 2)
        block = maxrl_coefficients(pair.mean(-1), 3)
        w = (3 * block.decoder).repeat_interleave(2)
        m = block.level.repeat_interleave(2)
        partner = pair.flip(-1).reshape(-1)
        if kind == "own_block_weight":  # the weight reads its own block
            w = w * (1 + pair.mean(-1)).repeat_interleave(2)
        thought, answer = w * (q - partner), w * (q - m)
        if kind == "sibling_answer":
            answer = w * (q - partner)
        if kind == "extra_half":
            return thought / 2, answer / 2, w / 2
        return thought, answer, w
    return coefficients


@pytest.mark.parametrize("theta,phi,delta", [(0.3, -0.4, -0.2), (-1.1, 0.7, 0.5)])
def test_root_bernoulli_identity(theta, phi, delta):
    t, f, d = (torch.tensor(a, dtype=torch.float64) for a in (theta, phi, delta))
    # The exact gradient of J_2(p) by autograd, checked against the review's central differences.
    leaves = [x.clone().requires_grad_(True) for x in (t, f, d)]
    px, v, q = bern_toy(*leaves)
    p = (1 - px) * ((1 - v[0]) * q[0, 0] + v[0] * q[0, 1]) + px * ((1 - v[1]) * q[1, 0] + v[1] * q[1, 1])
    exact = torch.stack(torch.autograd.grad(-(1 - p) - (1 - p) ** 2 / 2, leaves))
    torch.testing.assert_close(bern_j2_gradient(theta, phi, delta), exact, rtol=0, atol=1e-8)
    torch.testing.assert_close(bern_expected(t, f, d, production("crn")), exact, rtol=0, atol=1e-12)
    torch.testing.assert_close(bern_expected(t, f, d, production("iid_level")), exact, rtol=0, atol=1e-12)
    torch.testing.assert_close(bern_expected(t, f, d, production("crn", trained=True)), exact, rtol=1e-6, atol=1e-9)
    # The mutants' own reference: each mean-over-N mutant built from the same pieces matches when unmutated.
    torch.testing.assert_close(bern_expected(t, f, d, bern_mutant("none")), exact, rtol=0, atol=1e-12)
    for kind, component in (("own_block_weight", None), ("sibling_answer", 1), ("extra_half", None)):
        got = bern_expected(t, f, d, bern_mutant(kind))
        assert (got - exact).abs().max() > 1e-4, kind
        if component is not None:  # sibling subtraction breaks only the answer's gradient
            assert (got - exact).abs()[component] > 1e-4 and (got - exact).abs()[[0, 2]].max() < 1e-9
