"""The direct answer gradient's q."""

from __future__ import annotations

import torch

from postraining.latent_jepa.direct_walk_probe import direct_q
from postraining.latent_jepa.marginal import decoder_residual_map
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.rl import latent_policy, latent_terms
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
    with torch.no_grad():  # the reading after an update, at moved weights
        direct_q(mu.detach() + 1, sigma.detach(), ro, decoder, lattice)


def test_direct_actor_trains_the_mean_and_the_prototypes_take_only_the_decoded_term(tmp_path):
    import copy

    model, std, decoder, ro, lattice = rollout(tmp_path, 0)
    model.requires_grad_(True), std.requires_grad_(True), decoder.requires_grad_(True)
    behavior = copy.deepcopy(decoder).requires_grad_(False)
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    weight = torch.ones(ro.valid.shape[0])
    terms = latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.valid[:, :]), behavior=behavior,
                         lattice=lattice, advantage=torch.zeros(ro.valid.shape[0], 1), decoder_weight=weight, direct_actor=True)
    params = list(model.mu_proj.parameters()) + list(std.parameters()) + list(decoder.parameters())
    grads = torch.autograd.grad(terms["objective"], params, allow_unused=True)
    mu_grads = grads[:len(list(model.mu_proj.parameters()))]
    std_grads = grads[len(mu_grads):len(mu_grads) + len(list(std.parameters()))]
    assert any(g is not None and g.abs().sum() > 0 for g in mu_grads)
    assert all(g is None or (g == 0).all() for g in std_grads)
    # With the actor term zero-weighted the same prototypes' gradient is unchanged: the actor's path stops at behavior.
    plain = latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.valid[:, :]), behavior=behavior,
                         lattice=lattice, advantage=torch.zeros(ro.valid.shape[0], 1), decoder_weight=weight)
    d_a = torch.autograd.grad(latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.valid[:, :]), behavior=behavior,
                                           lattice=lattice, advantage=torch.zeros(ro.valid.shape[0], 1), decoder_weight=weight, direct_actor=True)["objective"],
                              list(decoder.parameters()), allow_unused=True)
    d_b = torch.autograd.grad(plain["objective"], list(decoder.parameters()), allow_unused=True)
    for a, b in zip(d_a, d_b):
        assert (a is None and b is None) or torch.equal(a, b)


def test_decoder_residual_vanishes_where_the_decoder_is_sure_and_is_centered():
    class D(torch.nn.Module):
        prototypes = torch.eye(3) * 4.0

        def forward(self, z):
            return z @ self.prototypes.T

    gen = torch.Generator().manual_seed(0)
    explore = decoder_residual_map(D(), .5, gen)
    sure = torch.tensor([[50.0, 0.0, 0.0]])
    assert torch.allclose(explore("answer", sure, None, None), sure, atol=1e-5)
    mu = torch.zeros(20000, 3)
    assert (explore("answer", mu, None, None) - mu).mean(0).abs().max() < .05
