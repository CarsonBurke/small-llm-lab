"""Encoding each group's prompt once (``Rollout.forced_latents(per_group=True)``)
against encoding every row's copy (the replay's current path).

The two are the same function: a group's rows hold one prompt, so
encoding it once and repeating it gives the same values, and the
encoder's gradient is the same sum of the rows' contributions. They
differ only in fp32 summation order (the encoder GEMMs at a sixteenth of
the rows; the group's gradients summed before the encoder instead of in
its weight GEMMs). Tolerance, fixed before measurement: per tensor,
max |per_group - per_row| <= ``ATOL_SCALE`` * max(1, max |per_row|), for
the policy's (mu, sigma) and the objective's gradient on every trainable
actor parameter."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa.rl import ACTOR_MODULES, latent_policy, latent_terms
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model, train_only
from postraining.tests.test_latent_jepa_think_rl import envs, varied_std  # noqa: F401 (fixture)

ATOL_SCALE = 1e-5


def close(new, ref, what):
    bound = ATOL_SCALE * max(1.0, float(ref.abs().max()))
    err = float((new.double() - ref.double()).abs().max())
    assert err <= bound, f"{what}: max abs error {err:.3g} > {bound:.3g}"


def test_per_group_encoding_matches_per_row_values_and_gradients(envs):  # noqa: F811
    _, think = envs
    model, decoder = latent_model()
    std = varied_std(model)
    ro = think.rollout(model, decoder, PROMPTS, std=std, generator=gen(12), group=4)
    ro.rewards = torch.rand(ro.rewards.shape, generator=gen(13))
    train_only(model, ACTOR_MODULES["latent"] + ("embed", "encoder", "encoder_proj"))
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    out = {}
    original = type(ro).forced_latents
    for per_group in (False, True):
        type(ro).forced_latents = lambda self, m, per_group_=per_group, **_: original(self, m, per_group=per_group_)
        try:
            mu, sigma = latent_policy(model, std, ro)
            terms = latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.actions()[3]))
            grads = torch.autograd.grad(terms["objective"], params)
        finally:
            type(ro).forced_latents = original
        out[per_group] = (mu, sigma, terms["objective"], grads)
    (mu0, s0, o0, g0), (mu1, s1, o1, g1) = out[False], out[True]
    close(mu1, mu0, "mu")
    close(s1, s0, "sigma")
    close(o1, o0, "objective")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any(float(g.abs().max()) > 0 for n, g in zip(names, g0) if n.startswith(("embed", "encoder"))), \
        "the encoder must take a gradient here"
    for name, a, b in zip(names, g1, g0):
        close(a, b, f"grad {name}")


def test_per_group_refuses_rows_that_are_not_prompt_groups(envs):  # noqa: F811
    _, think = envs
    model, decoder = latent_model()
    ro = think.rollout(model, decoder, PROMPTS, std=varied_std(model), generator=gen(14), group=2)
    ro.prompt_tokens = ro.prompt_tokens.roll(1, 0)  # every group now spans two prompts
    with pytest.raises(ValueError, match="different prompts"):
        ro.forced_latents(model, per_group=True)
