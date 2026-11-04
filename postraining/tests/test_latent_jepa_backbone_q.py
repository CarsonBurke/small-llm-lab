"""``policy.BackboneQ``, ``--baseline q``'s critic: its own trainable copy of
the pretrained actor's encoder and predictor and a linear projection to
Q(s_t, z_t) = c(s_t) + u(s_t) . eps_t. It starts equal to the actor and
shares no storage with it; its state before an action reads the prompt and
the earlier actions only; its regression reaches no actor parameter and the
actor's loss none of its; and only c = E_pi Q enters the baseline."""

from __future__ import annotations

import copy

import pytest
import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa.optim import split_parameters
from postraining.latent_jepa.rl import (ACTOR_MODULES, ENCODER_MODULES, actor_optimizers, latent_policy,
                                       masked_mean, q_step)
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model
from postraining.tests.test_latent_jepa_think_rl import K, envs, varied_std  # noqa: F401 (fixture)


def nonzero_head(critic: P.BackboneQ, seed: int = 0) -> P.BackboneQ:
    with torch.no_grad():
        critic.head.weight.normal_(generator=gen(seed))
        critic.head.bias.normal_(generator=gen(seed + 1))
    return critic


def setup(env, seed=6):
    model, decoder = latent_model()
    actor = copy.deepcopy(model)
    std = varied_std(actor)
    ro = env.rollout(actor, decoder, PROMPTS, std=std, generator=gen(seed), group=2)
    return model, actor, std, ro


def standardized(actor, std, ro):
    """The recorded standardized noise each action was drawn with, ``--baseline q``'s eps."""
    eps = ro.actions()[2]
    # It is the action's standardized deviation under the behavior policy that drew it.
    with torch.no_grad():
        mu, sigma = latent_policy(actor, std, ro)
    valid = ro.actions()[3]
    torch.testing.assert_close(eps[valid], ((ro.actions()[0] - mu) / sigma)[valid], rtol=1e-4, atol=1e-4)
    return eps


def test_critic_is_a_trainable_copy_of_the_pretrained_actor_with_its_own_storage():
    model, _ = latent_model()
    actor = copy.deepcopy(model).requires_grad_(False)
    critic = P.BackboneQ(model)
    names = {n.split(".")[0] for n, _ in critic.backbone.named_parameters()}
    assert names == set(P.BACKBONE_MODULES)
    expected = sum(1 for n, _ in model.named_parameters() if n.split(".")[0] in P.BACKBONE_MODULES)
    assert P.check_critic_copy(critic, model, actor) == expected
    assert all(p.requires_grad for p in critic.parameters()) and not critic.training
    assert critic.head.weight.abs().sum() == 0 and critic.head.bias.abs().sum() == 0
    # Training the critic leaves the source and the actor where they were.
    before = {n: p.clone() for n, p in actor.named_parameters()}
    with torch.no_grad():
        for p in critic.backbone.parameters():
            p.add_(1.0)
    assert all(torch.equal(p, before[n]) for n, p in actor.named_parameters())
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters() if n in before)
    with pytest.raises(ValueError, match="differs"):
        P.check_critic_copy(critic, model, actor)
    fresh = P.BackboneQ(model)
    with torch.no_grad():
        fresh.backbone.encoder_proj.bn.running_mean.add_(1.0)
    with pytest.raises(ValueError, match="buffer"):
        P.check_critic_copy(fresh, model, actor)
    with pytest.raises(ValueError):
        critic.train()
    assert critic.contract()["schema"] == P.BACKBONE_Q_SCHEMA


def test_check_rejects_a_critic_aliasing_the_actor():
    model, _ = latent_model()
    actor = copy.deepcopy(model)
    critic = P.BackboneQ(model)
    critic.backbone.predictor_in.weight = actor.predictor_in.weight
    with pytest.raises(ValueError, match="shares storage"):
        P.check_critic_copy(critic, model, actor)
    shared = P.BackboneQ(model)
    shared.backbone.encoder.pos = model.encoder.pos  # the source checkpoint's own tensor
    with pytest.raises(ValueError, match="shares storage"):
        P.check_critic_copy(shared, model, actor)


def test_a_fresh_critic_reads_the_actors_own_states(envs):
    """Copied backbone, same columns: before any step the critic's state at
    every action is the actor's state that produced that action's mean."""
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    with torch.no_grad():
        h_actor = latent_policy(actor, std, ro, states=True)[2]
        h_critic = critic.states(ro)
    assert h_critic.shape == h_actor.shape and h_critic.shape[1] == K + ro.valid.shape[1]
    torch.testing.assert_close(h_critic, h_actor, rtol=1e-5, atol=1e-5)


def test_the_state_before_an_action_never_reads_it_or_the_future(envs):
    """Perturbing action j (a thought or an answer latent) changes the
    critic's states after j only, and the gold answer is no input at all."""
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    with torch.no_grad():
        base = critic.states(ro)
    width = K + ro.valid.shape[1]
    for j in (0, K - 1, K, K + 1):
        moved = copy.copy(ro)
        if j < K:
            cols = range(ro.prompt_latents.shape[1] - 2 - K, ro.prompt_latents.shape[1] - 2)
            moved.prompt_latents = ro.prompt_latents.clone()
            moved.prompt_latents[:, cols[j]] += 3.0
        else:
            moved.latents = ro.latents.clone()
            moved.latents[:, j - K] += 3.0
        with torch.no_grad():
            h = critic.states(moved)
        torch.testing.assert_close(h[:, : j + 1], base[:, : j + 1], rtol=0, atol=0)
        if j + 1 < width:
            assert not torch.allclose(h[:, j + 1 :], base[:, j + 1 :])


def test_c_is_the_mean_of_q_over_the_action_noise(envs):
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = nonzero_head(P.BackboneQ(model))
    eps = standardized(actor, std, ro)
    with torch.no_grad():
        c, q = critic(ro, eps)
        c2, q2 = critic(ro, -eps)
    torch.testing.assert_close(c, c2, rtol=0, atol=0)
    torch.testing.assert_close((q + q2) / 2, c)
    assert not torch.allclose(q, c)
    fresh_c, fresh_q = P.BackboneQ(model)(ro, eps)
    assert (fresh_c == 0).all() and (fresh_q == 0).all()


def test_critic_and_actor_gradients_never_cross(envs):
    _, env = envs
    model, actor, std, ro = setup(env)
    for name in ACTOR_MODULES["latent"] + ENCODER_MODULES:
        getattr(actor, name).requires_grad_(True)
    critic = nonzero_head(P.BackboneQ(model))
    eps = standardized(actor, std, ro)
    ro.rewards = torch.rand(len(ro.valid), generator=gen(3))
    valid = ro.actions()[3]
    q = critic(ro, eps)[1]
    masked_mean((q - ro.rewards[:, None]).square(), valid).backward()
    assert all(p.grad is None for p in actor.parameters()) and all(p.grad is None for p in std.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in critic.backbone.predictor.parameters())
    assert all(p.grad is not None for p in critic.backbone.encoder.parameters())
    critic.zero_grad(set_to_none=True)
    # The actor's own pass, encoder included, reaches none of the critic's parameters.
    mu, sigma = latent_policy(actor, std, ro)
    (mu.square().sum() + sigma.sum()).backward()
    assert all(p.grad is None for p in critic.parameters())
    assert any(p.grad is not None for p in actor.encoder.parameters())


def test_q_step_serves_the_values_it_was_fitted_on_then_moves_only_the_critic(envs):
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    opt, matrix = actor_optimizers(critic, list(critic.backbone.parameters()), list(critic.head.parameters()),
                                   optimizer="adamw", actor_lr=1e-3, std_lr=1e-2, fused=False)
    assert matrix is None
    eps = standardized(actor, std, ro)
    ro.rewards = torch.rand(len(ro.valid), generator=gen(4))
    valid = ro.actions()[3]
    actor_before = {n: p.clone() for n, p in actor.named_parameters()}
    tags = {}
    for step in range(3):
        c, u, q = critic.values(ro, eps)
        assert torch.equal((c, q)[1], critic(ro, eps)[1])
        served = c.detach().clone(), q.detach().clone()
        c2, q2 = q_step(critic, opt, matrix, c, u, eps, ro.rewards, valid, tags)
        assert not c2.requires_grad and torch.equal(c2, served[0]) and torch.equal(q2, served[1])
        # A zero head passes no gradient to the backbone at the first step; the head's step lets it through.
        assert (tags["grad/q_backbone"] == 0.0) == (step == 0) and tags["grad/q_head"] > 0
    assert critic.head.weight.abs().sum() > 0
    assert any(not torch.equal(p, s) for p, s in zip(critic.backbone.parameters(), model.parameters()))
    assert all(torch.equal(p, actor_before[n]) for n, p in actor.named_parameters())


def test_critic_optimizer_routes_like_the_actor():
    """NorMuon takes the copied hidden matrices at the matrix rate; the
    interface layers, embeddings, positions and vectors stay on Adam at the
    actor's rate, the head alone at the head's; nothing in both, nothing
    left out, no weight decay."""
    model, _ = latent_model()
    critic = P.BackboneQ(model)
    matrices, _, rest = split_parameters(critic, critic.interface_layers())
    ids = {id(p) for p in matrices}
    assert all(id(p) not in ids for layer in critic.interface_layers() for p in layer.parameters())
    assert id(critic.backbone.predictor.blocks[0].qkv.weight) in ids
    assert id(critic.backbone.encoder_proj.inp.weight) in ids
    opt, matrix = actor_optimizers(critic, list(critic.backbone.parameters()), list(critic.head.parameters()),
                                   optimizer="normuon", actor_lr=1e-5, std_lr=1e-3, matrix_lr=1e-4, fused=False)
    backbone, head = opt.param_groups
    assert (backbone["lr"], head["lr"], matrix.param_groups[0]["lr"]) == (1e-5, 1e-3, 1e-4)
    assert {id(p) for p in head["params"]} == {id(p) for p in critic.head.parameters()}
    assert {id(p) for p in matrix.param_groups[0]["params"]} == ids
    adam = {id(p) for p in backbone["params"]}
    assert adam.isdisjoint(ids) and len(adam) + len(ids) == len(list(critic.backbone.parameters()))
    assert all(g["weight_decay"] == 0 for g in (*opt.param_groups, *matrix.param_groups))


def test_q_step_with_normuon_moves_every_critic_matrix(envs):
    from postraining.latent_jepa.rl import parse_args, set_matrix_momentum
    from postraining.latent_jepa.telemetry import resolve

    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    opt, matrix = actor_optimizers(critic, list(critic.backbone.parameters()), list(critic.head.parameters()),
                                   optimizer="normuon", actor_lr=1e-3, std_lr=1e-2, matrix_lr=1e-2, fused=False)
    args = parse_args(["--run-dir", "u", "--pretrain", "u", "--arm", "latent", "--estimator", "score",
                       "--initial-std", "0.05", "--optimizer", "normuon"])
    eps = standardized(actor, std, ro)
    ro.rewards = torch.rand(len(ro.valid), generator=gen(4))
    valid = ro.actions()[3]
    start = [p.clone() for p in matrix.param_groups[0]["params"]]
    tags = {}
    for it in range(2):
        set_matrix_momentum(matrix, it, args)
        c, u, _ = critic.values(ro, eps)
        q_step(critic, opt, matrix, c, u, eps, ro.rewards, valid, tags)
        assert all(p.grad is None for p in critic.parameters())  # freed once stepped
    assert matrix.param_groups[0]["momentum"] == pytest.approx(0.85 + 0.1 / 300)
    assert all(not torch.equal(p, p0) for p, p0 in zip(matrix.param_groups[0]["params"], start))
    tags = resolve(tags)
    assert tags["q/adam_snr_head"] > 0 and "q/adam_snr_backbone" in tags


def test_per_group_prompt_encoding_is_the_full_encoding(envs):
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    full = ro.forced_latents(critic.backbone)
    once = ro.forced_latents(critic.backbone, per_group=True)
    torch.testing.assert_close(once, full, rtol=1e-6, atol=1e-6)
    # And its gradient: the same encoder gradient from one encoding per group.
    grads = []
    for per_group in (False, True):
        critic.zero_grad(set_to_none=True)
        ro.forced_latents(critic.backbone, per_group=per_group).square().sum().backward()
        grads.append([p.grad.clone() for p in critic.backbone.encoder.parameters()])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    mixed = copy.copy(ro)
    mixed.prompt_tokens = ro.prompt_tokens.roll(1, 0)  # each group now straddles two prompts
    if not torch.equal(mixed.prompt_tokens, ro.prompt_tokens):
        with pytest.raises(ValueError, match="different prompts"):
            mixed.forced_latents(critic.backbone, per_group=True)


def test_report_credit_reads_the_backbone_critic_on_every_action(envs):
    from postraining.latent_jepa.report_credit import action_credit_rows

    _, env = envs
    model, actor, std, ro = setup(env)
    critic = nonzero_head(P.BackboneQ(model))
    rows = action_credit_rows(actor, std, critic, ro, latent_policy)
    with torch.no_grad():
        c, q = critic(ro, standardized(actor, std, ro))
    valid = ro.actions()[3]
    assert [len(r) for r in rows] == valid.sum(1).tolist()
    for i, row in enumerate(rows):
        cols = valid[i].nonzero()[:, 0].tolist()
        assert [a["q"] for a in row] == pytest.approx(q[i, cols].tolist())
        assert [a["baseline"] for a in row] == pytest.approx(c[i, cols].tolist())


def test_q_step_stein_target_fits_u_to_the_derivatives(envs):
    """--q-target stein: u's step reads d alone, not G's projection on eps;
    with d = 0 and c already at G the loss is |u|^2, so u shrinks."""
    _, env = envs
    model, actor, std, ro = setup(env)
    critic = P.BackboneQ(model)
    opt, matrix = actor_optimizers(critic, list(critic.backbone.parameters()), list(critic.head.parameters()),
                                   optimizer="adamw", actor_lr=1e-3, std_lr=1e-2, fused=False)
    eps = standardized(actor, std, ro)
    ro.rewards = torch.rand(len(ro.valid), generator=gen(4))
    valid = ro.actions()[3]
    k = eps.shape[-1]
    target = torch.randn(len(ro.valid), valid.shape[1], k, generator=gen(5)) * valid[..., None]
    tags = {}
    with pytest.raises(ValueError, match="derivatives"):
        c, u, _ = critic.values(ro, eps)
        q_step(critic, opt, matrix, c, u, eps, ro.rewards, valid, tags, "stein")
    errors = []
    for _ in range(4):
        c, u, _ = critic.values(ro, eps)
        errors.append(float(masked_mean((u.detach() - target).square().sum(-1), valid)))
        q_step(critic, opt, matrix, c, u, eps, ro.rewards, valid, tags, "stein", target)
    assert errors[-1] < errors[0]
