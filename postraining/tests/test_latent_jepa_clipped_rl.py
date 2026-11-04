"""``rl.py --surrogate clipped``: main's clip-higher PPO surrogate
(``core.clipped_policy_loss``, epsilon_low 0.20, epsilon_high 0.28) on the
score estimators' per-action ratios (latent and token), normalized per trajectory as
the unclipped surrogate (the latent score default); and the default
``--no-kl-control``: no KL trust region, the KL a diagnostic (batch mean and
per-action spread)."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.model import TokenLM
from postraining.latent_jepa.telemetry import resolve
from postraining.latent_jepa.rl import (CLIP_HIGH, CLIP_LOW, ENCODER_MODULES, clip_tags, latent_policy, latent_terms,
                                        parse_args, policy_parameters, token_actions, token_logits, token_terms,
                                        trajectory_mean)
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen
from postraining.tests.test_latent_jepa_think_rl import K, envs, varied_std  # noqa: F401
from postraining.tests.test_latent_jepa_unfreeze_rl import advantage_for, model_and_decoder

CLIP = (CLIP_LOW, CLIP_HIGH)


def test_the_bounds_are_mains_clip_higher_defaults():
    import inspect

    from postraining.core import clipped_policy_loss

    defaults = inspect.signature(clipped_policy_loss).parameters
    assert CLIP == (defaults["epsilon_low"].default, defaults["epsilon_high"].default) == (0.20, 0.28)


def rollout_and_moved_actor(env, encoder=False):
    """A rollout, its behavior policy, and an actor moved away from it so the
    ratios straddle both clip bounds."""
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    actor = copy.deepcopy(model)
    params, _ = policy_parameters("latent", actor, decoder, train_encoder=encoder)
    with torch.no_grad():
        for i, p in enumerate(params):
            p.add_(0.05 * p.abs().mean() * torch.randn(p.shape, generator=gen(30 + i)))
    return actor, std, decoder, ro, old, params


def test_clipped_surrogate_is_ppo_with_asymmetric_bounds(envs):  # noqa: F811
    _, env = envs
    actor, std, decoder, ro, old, params = rollout_and_moved_actor(env)
    adv = advantage_for(ro)
    region = torch.ones_like(ro.actions()[3])
    terms = latent_terms(actor, std, None, decoder, ro, old, None, "score", region, advantage=adv, clip=CLIP)
    # The reference: per action min(r A, clip(r, 1 - eps_low, 1 + eps_high) A), sign-corrected (minimized),
    # summed over each trajectory's valid actions and averaged over rows.
    mu, sigma = latent_policy(actor, std, ro)
    actions, _, _, valid = ro.actions()
    ratio = (P.log_prob(actions, mu, sigma) - P.log_prob(actions, *old)).exp()
    manual = trajectory_mean(-torch.minimum(ratio * adv, ratio.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH) * adv), valid)
    torch.testing.assert_close(terms["objective"], manual, rtol=1e-5, atol=1e-6)
    # The fixture straddles both bounds and binds the clip in both signs: the test exercises the asymmetry.
    r = ratio.detach()[valid]
    a = adv[valid]
    assert bool(((r > 1 + CLIP_HIGH) & (a >= 0)).any()) and bool(((r < 1 - CLIP_LOW) & (a < 0)).any())
    assert bool(((r > 1 + CLIP_HIGH) & (a < 0)).any())  # unclipped harmful direction
    # Gradient: zero exactly through the binding actions; the rest is the unclipped surrogate's.
    binds = ((adv > 0) & (ratio.detach() > 1 + CLIP_HIGH) | (adv < 0) & (ratio.detach() < 1 - CLIP_LOW)) & valid
    unclipped = latent_terms(actor, std, None, decoder, ro, old, None, "score", region,
                             advantage=adv.masked_fill(binds, 0.0))
    g_clip = torch.autograd.grad(terms["objective"], params)
    g_ref = torch.autograd.grad(unclipped["objective"], params)
    for a_, b_ in zip(g_clip, g_ref):
        torch.testing.assert_close(a_, b_, rtol=1e-4, atol=1e-7)
    tags = resolve(clip_tags(terms, CLIP, "post_update"))
    assert tags["clip/post_update_binding_fraction"] == pytest.approx(float(binds.sum() / valid.sum()))
    outside = ((r < 1 - CLIP_LOW) | (r > 1 + CLIP_HIGH)).float().mean()
    assert tags["clip/post_update_fraction"] == pytest.approx(float(outside))
    assert tags["kl/post_update_k3"] == pytest.approx(float((r - 1 - r.log()).mean()), rel=1e-4)


def test_on_a_fresh_batch_the_clip_cannot_bind_the_first_step(envs):  # noqa: F811
    """At the behavior policy every ratio is 1: the clipped surrogate's value
    and gradient are the unclipped one's (PPO's clip only bounds later epochs)."""
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    params, _ = policy_parameters("latent", model, decoder, train_encoder=True)
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    adv = advantage_for(ro)
    region = torch.ones_like(ro.actions()[3])
    clipped = latent_terms(model, std, None, decoder, ro, old, None, "score", region, advantage=adv, clip=CLIP)
    plain = latent_terms(model, std, None, decoder, ro, old, None, "score", region, advantage=adv)
    torch.testing.assert_close(clipped["objective"], plain["objective"])
    for a, b in zip(torch.autograd.grad(clipped["objective"], params), torch.autograd.grad(plain["objective"], params)):
        torch.testing.assert_close(a, b)
    tags = resolve(clip_tags(clipped, CLIP, "pre_update"))
    assert tags["clip/pre_update_fraction"] == 0 and tags["ratio/pre_update_mean"] == pytest.approx(1.0)


def test_clipped_surrogate_reaches_the_encoder_and_leaves_the_frozen_groups(envs):  # noqa: F811
    _, env = envs
    for encoder in (False, True):
        actor, std, decoder, ro, old, params = rollout_and_moved_actor(env, encoder)
        terms = latent_terms(actor, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.actions()[3]),
                             advantage=advantage_for(ro), clip=CLIP)
        terms["objective"].backward()
        trained = {n.split(".")[0] for n, p in actor.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert trained == {"predictor_in", "predictor", "mu_proj"} | (set(ENCODER_MODULES) if encoder else set())
        assert decoder.prototypes.grad is None


def token_rollout_and_moved_actor(env):
    """As ``rollout_and_moved_actor``, for the token arm's categorical policy
    over K free thinking tokens and the answer."""
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    ro = env.token_rollout(lm, PROMPTS, temperature=1.0, generator=gen(11), group=2)
    with torch.no_grad():
        old = token_logits(lm, ro, 1.0).log_softmax(-1)
    actor = copy.deepcopy(lm)
    with torch.no_grad():
        for i, p in enumerate(actor.parameters()):
            p.add_(1.0 * p.abs().mean() * torch.randn(p.shape, generator=gen(30 + i)))
    return actor, ro, old


def test_token_clipped_surrogate_is_ppo_with_asymmetric_bounds(envs):  # noqa: F811
    _, env = envs
    actor, ro, old = token_rollout_and_moved_actor(env)
    assert ro.think == K
    actions, valid = token_actions(ro)
    adv = torch.randn(actions.shape, generator=gen(5))
    terms = token_terms(actor, ro, old, 1.0, "score", advantage=adv, clip=CLIP)
    logp = token_logits(actor, ro, 1.0).log_softmax(-1)
    r = (logp.gather(-1, actions[..., None]) - old.gather(-1, actions[..., None]))[..., 0].exp()
    reference = trajectory_mean(-torch.minimum(r * adv, r.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH) * adv), valid)
    torch.testing.assert_close(terms["objective"], reference)
    tags = resolve(clip_tags(terms, CLIP, "post_update"))
    # The moved actor straddles both bounds, so the test discriminates the asymmetry.
    rv = r[valid]
    assert (rv < 1 - CLIP_LOW).any() and (rv > 1 + CLIP_HIGH).any()
    assert tags["clip/post_update_fraction"] == pytest.approx(float(((rv < 1 - CLIP_LOW) | (rv > 1 + CLIP_HIGH))
                                                                   .float().mean()))
    # The binding fraction counts only actions whose advantage the clip cut off.
    lr = r.log()
    binds = ((adv > 0) & (lr > math.log1p(CLIP_HIGH)) | (adv < 0) & (lr < math.log1p(-CLIP_LOW)))[valid]
    assert binds.any() and tags["clip/post_update_binding_fraction"] == pytest.approx(float(binds.float().mean()))
    # The K thinking tokens are credited: with the answer's advantages zeroed, a gradient remains.
    assert terms["mask"][:, :K].all()
    think_only = adv.clone()
    think_only[:, K:] = 0
    token_terms(actor, ro, old, 1.0, "score", advantage=think_only, clip=CLIP)["objective"].backward()
    assert sum(float(p.grad.abs().sum()) for p in actor.parameters() if p.grad is not None) > 0


def test_token_clipped_surrogate_equals_the_unclipped_one_on_a_fresh_batch(envs):  # noqa: F811
    _, env = envs
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    ro = env.token_rollout(lm, PROMPTS, temperature=1.0, generator=gen(11), group=2)
    with torch.no_grad():
        old = token_logits(lm, ro, 1.0).log_softmax(-1)
    # A nonzero advantage on every action, so the gradients compared are not trivially zero.
    adv = torch.randn(token_actions(ro)[0].shape, generator=gen(5))
    grads = []
    for clip in (CLIP, None):
        lm.zero_grad(set_to_none=True)
        terms = token_terms(lm, ro, old, 1.0, "score", advantage=adv, clip=clip)
        terms["objective"].backward()
        grads.append([p.grad.clone() for p in lm.parameters()])
    assert sum(float(g.abs().sum()) for g in grads[0]) > 0
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)
    tags = resolve(clip_tags(token_terms(lm, ro, old, 1.0, "score", advantage=adv, clip=CLIP), CLIP, "pre_update"))
    assert tags["clip/pre_update_fraction"] == 0 and tags["ratio/pre_update_mean"] == pytest.approx(1.0)


BASE = ["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score", "--initial-std", "0.1",
        "--think-slots", "8"]


def test_parse_args_clip_and_kl_control():
    a = parse_args(BASE)  # the defaults: clip-higher, no trust region
    assert (a.surrogate, a.kl_control, a.clip_low, a.clip_high) == ("clipped", False, 0.20, 0.28)
    assert (a.target_kl, a.kl_stop, a.retries, a.actor_lr, a.std_lr, a.actor_epochs) == (None, None, None, 1e-5,
                                                                                          3e-4, 1)
    d = parse_args(BASE + ["--kl-control", "--surrogate", "unclipped"])  # the historical runs' contract
    assert (d.surrogate, d.kl_control, d.target_kl, d.kl_stop, d.retries, d.actor_lr) == (
        "unclipped", True, 0.02, 2.0, 8, 1e-4)
    # The other estimators keep the defaults they were measured with.
    token = ["--run-dir", "r", "--pretrain", "p", "--arm", "token", "--estimator", "score", "--temperature", "1"]
    sft = BASE[:6] + ["--estimator", "sft", "--initial-std", "0.1"]
    for other in (token, sft):
        o = parse_args(other)
        assert (o.surrogate, o.kl_control, o.actor_lr, o.target_kl) == ("unclipped", True, 1e-4, 0.02)
    # The token arm takes the clipped, uncontrolled recipe only with its own measured rate.
    t = parse_args(token + ["--surrogate", "clipped", "--no-kl-control", "--actor-lr", "5e-5"])
    assert (t.surrogate, t.kl_control, t.actor_lr, t.target_kl, t.clip_low, t.clip_high) == (
        "clipped", False, 5e-5, None, 0.20, 0.28)
    for bad in (BASE + ["--target-kl", "0.02"], BASE + ["--retries", "0"], BASE + ["--kl-stop", "2"],
                BASE + ["--surrogate", "unclipped", "--clip-high", "0.3"], BASE + ["--clip-low", "1.0"],
                token + ["--no-kl-control"], token + ["--surrogate", "clipped", "--no-kl-control"],
                sft + ["--surrogate", "clipped"]):
        with pytest.raises(SystemExit):
            parse_args(bad)
    assert math.isclose(parse_args(BASE + ["--clip-high", "0.3"]).clip_high, 0.3)


def test_kl_spread_reports_per_action_quantiles_and_the_raw_maximum():
    from postraining.latent_jepa.rl import KL_SPIKE, kl_spread_tags

    g = gen(40)
    mean = torch.rand(64, 10, generator=g).square() * 0.05
    mean[3, 9] = 7.5  # one spike, in an answer slot: reported as is, never clamped
    scale = torch.rand(64, 10, generator=g) * 1e-4
    valid = torch.rand(64, 10, generator=g) > 0.2
    valid[3, 9] = True
    mean[~valid] = 100.0  # invalid slots never count
    assert kl_spread_tags({"kl_valid": torch.zeros_like(valid), "kl_actions": {"": mean}}) == {}
    tags = resolve(kl_spread_tags({"kl_valid": valid,
                                   "kl_actions": {"": mean + scale, "_mean_part": mean, "_scale_part": scale}}))
    v = (mean + scale)[valid]
    assert tags["kl/post_update_action_max"] == pytest.approx(7.5 + float(scale[3, 9]))
    assert tags["kl/post_update_action_max_column"] == 9
    for p in (50, 90, 99):
        assert tags[f"kl/post_update_action_p{p}"] == pytest.approx(float(torch.quantile(v, p / 100)))
    assert tags["kl/post_update_action_scale_part_max"] == pytest.approx(float(scale[valid].max()))
    assert tags["kl/post_update_action_mean_part_p50"] <= tags["kl/post_update_action_p50"]
    assert tags["kl/post_update_action_above_spike_fraction"] == pytest.approx(float((v > KL_SPIKE).float().mean()))
