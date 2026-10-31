"""The direct answer gradient's q."""

from __future__ import annotations

import torch

from postraining.latent_jepa.direct_walk_probe import direct_q
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.rl import latent_policy
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def rollout(tmp_path, think):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=think, think_positions=2 if think else None)
    std, lattice = fixed_std(model), None
    lattice = env.answer_lattice(PROMPTS, 4, "cpu")
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std, group=4, horizon=lattice.horizon, generator=gen(0))
    return model, std, decoder, ro, lattice


def test_direct_q_is_the_rollouts_q_with_a_gradient_only_through_answer_actions(tmp_path):
    model, std, decoder, ro, lattice = rollout(tmp_path, 6)
    mu, sigma = latent_policy(model, std, ro)
    mu = mu.detach().requires_grad_(True)
    q = direct_q(mu, sigma.detach(), ro, decoder, lattice)
    plain = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
    assert torch.allclose(q.detach(), plain, rtol=1e-3, atol=1e-6)
    grad = torch.autograd.grad(q.sum(), mu)[0]
    assert (grad[:, :6] == 0).all() and grad[:, 6:].abs().sum() > 0


def test_a_replay_that_is_not_the_rollout_fails_closed(tmp_path):
    model, std, decoder, ro, lattice = rollout(tmp_path, 0)
    mu, sigma = latent_policy(model, std, ro)
    try:
        direct_q(mu.detach() + 1, sigma.detach(), ro, decoder, lattice)
    except ValueError as e:
        assert "differ" in str(e)
    else:
        raise AssertionError("expected a failure")
