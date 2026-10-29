"""``rl.py --train-encoder`` and ``--train-decoder``: the encoder trains
through the forced latents the policy conditions on, the prototype decoder
as a categorical policy over each answer latent's token, on its exact token
marginal E[R | z] (``marginal.py``). The encoder takes the exact score
gradient and the decoder the exact gradient of E[R | z]; alone or together
they move exactly the named groups and count in the KL; the sampled
decoder keeps every Gaussian draw of the argmax run."""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.model import LatentConfig, LatentModel, PrototypeDecoder
from postraining.latent_jepa.rl import (ACTOR_MODULES, ENCODER_MODULES, decode_terms, grad_norms, latent_policy,
                                        latent_terms, parse_args, policy_parameters)
from postraining.latent_jepa.telemetry import resolve
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen
from postraining.tests.test_latent_jepa_text import SMALL
from postraining.tests.test_latent_jepa_think_rl import K, envs, varied_std  # noqa: F401


def model_and_decoder(seed=0):
    """A small prototype-anchor model with DISReg's span modules (as the
    parent has: they sit outside the policy and must stay frozen) and its
    frozen prototype decoder, as ``load_grader`` builds it."""
    torch.manual_seed(seed)
    model = LatentModel(LatentConfig(**SMALL, span_weight=0.5)).eval().requires_grad_(False)
    decoder = PrototypeDecoder(torch.nn.Parameter(model.prototypes.detach().clone(), requires_grad=False)).eval()
    return model, decoder


def score_terms(actor, std, decoder, ro, advantage, behavior=None, lattice=None, decoder_weight=None):
    with torch.no_grad():
        old = latent_policy(actor, std, ro)
    region = torch.ones_like(ro.actions()[3])
    return latent_terms(actor, std, None, decoder, ro, old, None, "score", region, advantage=advantage,
                        behavior=behavior, lattice=lattice, decoder_weight=decoder_weight)


def spelling_rollout(env, decoder, ro):
    """``ro`` with each answer latent moved onto its gold token's prototype,
    so E[R | z] is sizable but short of 1 (0.82-0.94 here): a random
    model's own latents never spell the gold answer."""
    ids = [env.vocab.token_bytes(i) for i in range(env.vocab.text_ids)]
    latents = ro.latents.clone()
    for r, answer in enumerate(a for a in PROMPTS.answers for _ in range(ro.group)):
        spelled = [ids.index(bytes([b])) for b in answer.encode()] + [env.vocab.end_answer]
        for j, t in enumerate(spelled[:int(ro.valid[r].sum())]):
            latents[r, j] = decoder.prototypes[t]
    return dataclasses.replace(ro, latents=latents), env.answer_lattice(PROMPTS, ro.group)


def advantage_for(ro):
    """A fixed nonzero advantage per action (B, K + A): the gradients under
    test must not depend on a tiny random model happening to score."""
    return torch.randn(ro.actions()[3].shape, generator=gen(21))


@pytest.mark.parametrize("encoder,decoder_trains", [(False, False), (True, False), (False, True)])
def test_policy_parameters_train_exactly_the_named_groups(encoder, decoder_trains):
    model, decoder = model_and_decoder()
    params, extra = policy_parameters("latent", model, decoder, encoder, decoder_trains)
    modules = ACTOR_MODULES["latent"] + (ENCODER_MODULES if encoder else ())
    expected = {name for name, _ in model.named_parameters() if name.split(".")[0] in modules}
    assert {name for name, p in model.named_parameters() if p.requires_grad} == expected
    assert decoder.prototypes.requires_grad == decoder_trains
    assert not model.prototypes.requires_grad  # the actor's own copy is not the decoder
    assert set(extra) == {name for name, on in (("encoder", encoder), ("decoder", decoder_trains)) if on}
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad} | (
        {id(decoder.prototypes)} if decoder_trains else set())


@pytest.mark.parametrize("which", [0, 1])
def test_forced_latents_replay_the_free_runs_encodings(envs, which):  # noqa: F811
    env = envs[which]
    model, decoder = model_and_decoder()
    ro = env.rollout(model, decoder, PROMPTS, std=varied_std(model), generator=gen(6), group=2)
    torch.testing.assert_close(ro.forced_latents(model), ro.prompt_latents, rtol=0, atol=1e-6)


def test_encoder_gets_the_exact_score_gradient_and_moves_the_kl(envs):  # noqa: F811
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    actor = copy.deepcopy(model)
    _, extra = policy_parameters("latent", actor, decoder, train_encoder=True)
    adv = advantage_for(ro)
    terms = score_terms(actor, std, decoder, ro, adv)
    grads = torch.autograd.grad(terms["objective"], extra["encoder"], allow_unused=True)
    by_module = {name: 0.0 for name in ENCODER_MODULES}
    for (name, p), g in zip(((n, p) for n, p in actor.named_parameters() if n.split(".")[0] in ENCODER_MODULES),
                            grads):
        by_module[name.split(".")[0]] += 0.0 if g is None else float(g.square().sum())
    assert all(v > 0 for v in by_module.values()), by_module
    # Not detached anywhere: the autograd directional derivative is the objective's finite difference.
    direction = [torch.randn(p.shape, generator=gen(i)) for i, p in enumerate(extra["encoder"])]
    analytic = sum(float((g * d).sum()) for g, d in zip(grads, direction) if g is not None)

    def objective_at(step):
        moved = copy.deepcopy(actor)
        with torch.no_grad():
            for p, d in zip(policy_parameters("latent", moved, decoder, train_encoder=True)[1]["encoder"], direction):
                p.add_(step * d)
        old = latent_policy(actor, std, ro)
        region = torch.ones_like(ro.actions()[3])
        with torch.no_grad():
            return float(latent_terms(moved, std, None, decoder, ro, old, None, "score", region,
                                      advantage=adv)["objective"].double())

    h = 1e-3
    numeric = (objective_at(h) - objective_at(-h)) / (2 * h)
    assert analytic == pytest.approx(numeric, rel=0.05, abs=1e-4) and abs(analytic) > 1e-3
    # The encoder's change of every action's distribution counts in the trust region.
    with torch.no_grad():
        actor.encoder_proj.out.weight.add_(0.05 * torch.randn(actor.encoder_proj.out.weight.shape, generator=gen(4)))
    moved = latent_terms(actor, std, None, decoder, ro, latent_policy(model, std, ro), None, "score",
                         torch.ones_like(ro.actions()[3]), advantage=adv)
    assert float(moved["kl"]) > 1e-6


@pytest.mark.parametrize("encoder,decoder_trains", [(True, False), (False, True), (True, True)])
def test_one_step_moves_exactly_the_trained_groups(envs, encoder, decoder_trains):  # noqa: F811
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2,
                     horizon=env.answer_lattice(PROMPTS, 2).horizon if decoder_trains else None)
    behavior = lattice = None
    if decoder_trains:
        ro, lattice = spelling_rollout(env, decoder, ro)
        behavior = copy.deepcopy(decoder)
    actor = copy.deepcopy(model)
    params, extra = policy_parameters("latent", actor, decoder, encoder, decoder_trains)
    before = {n: p.detach().clone() for n, p in actor.named_parameters()} | {
        "decoder": decoder.prototypes.detach().clone()}
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    terms = score_terms(actor, std, decoder, ro, advantage_for(ro), behavior, lattice)
    terms["objective"].backward()
    norms = resolve(grad_norms(actor, std, "latent", extra))  # the std head is fixed here: no gradient
    assert set(norms) == {"grad/trunk", "grad/thought_mean", "grad/thought_std", *(f"grad/{n}" for n in extra)}
    assert all(v > 1e-6 for k, v in norms.items() if k != "grad/thought_std"), norms
    opt.step()
    after = {n: p.detach() for n, p in actor.named_parameters()} | {"decoder": decoder.prototypes.detach()}
    moved = {n.split(".")[0] for n in before if not torch.equal(before[n], after[n])}
    assert moved == set(ACTOR_MODULES["latent"]) | (set(ENCODER_MODULES) if encoder else set()) | (
        {"decoder"} if decoder_trains else set())
    if decoder_trains:
        # The exact gradient ascends E[R | z] at the batch's latents.
        stepped = score_terms(actor, std, decoder, ro, advantage_for(ro), behavior, lattice)
        assert 0.5 < float(terms["decoder_expected_reward"]) < float(stepped["decoder_expected_reward"]) < 1


def test_sampled_decoder_keeps_every_gaussian_draw(envs):  # noqa: F811
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    a = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=4)
    b = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=4, decode_generator=gen(99))
    c = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=4, decode_generator=gen(99))
    assert torch.equal(b.tokens, c.tokens)  # the token stream is its own generator's
    torch.testing.assert_close(a.prompt_latents, b.prompt_latents, rtol=0, atol=0)  # thoughts
    w = min(a.latents.shape[1], b.latents.shape[1])
    # z, not the token, is fed back: the latent chain is the argmax run's draw for draw.
    torch.testing.assert_close(a.latents[:, :w], b.latents[:, :w], rtol=0, atol=0)
    torch.testing.assert_close(a.noise[:, :w], b.noise[:, :w], rtol=0, atol=0)
    argmax = decoder(b.latents).argmax(-1)
    assert bool((argmax != b.tokens)[b.valid].any())  # it does sample (a random model's softmax is wide)
    assert torch.equal(decoder(a.latents).argmax(-1)[a.valid], a.tokens[a.valid])


def test_decoder_term_is_the_exact_gradient_of_the_token_marginal(envs):  # noqa: F811
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2,
                     horizon=env.answer_lattice(PROMPTS, 2).horizon)
    ro, lattice = spelling_rollout(env, decoder, ro)
    behavior = copy.deepcopy(decoder)
    _, extra = policy_parameters("latent", copy.deepcopy(model), decoder, train_decoder=True)
    adv = advantage_for(ro)
    terms = score_terms(model, std, decoder, ro, adv, behavior, lattice)
    (grad,) = torch.autograd.grad(terms["objective"], extra["decoder"])
    # -grad of the row mean of E[R | z] at the recorded latents, and nothing else: no token was drawn.
    expected = expected_exact_match(decoder(ro.latents).log_softmax(-1), ro.valid, lattice)
    (manual,) = torch.autograd.grad(-expected.float().mean(), extra["decoder"])
    torch.testing.assert_close(grad, manual)
    assert 0.5 < float(expected.mean()) < 0.99 and float(grad.norm()) > 1e-3
    assert float(terms["kl_decoder"]) == 0.0
    # The latent actions' surrogate is the Gaussian score alone: the objectives differ by -mean E[R | z].
    plain = score_terms(model, std, decoder, ro, adv)
    torch.testing.assert_close(terms["objective"] - plain["objective"], -expected.float().mean())
    # The decoder's change counts in the KL, beside the Gaussian's.
    with torch.no_grad():
        decoder.prototypes.add_(0.1 * torch.randn(decoder.prototypes.shape, generator=gen(10)))
    moved = score_terms(model, std, decoder, ro, adv, behavior, lattice)
    assert float(moved["kl_decoder"]) > 1e-4
    assert float(moved["kl"]) == pytest.approx(float(moved["kl_decoder"]) * float(ro.valid.sum())
                                               / float(ro.actions()[3].sum()), rel=1e-4)


def test_the_sampled_decoder_needs_its_lattices(envs):  # noqa: F811
    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    with pytest.raises(ValueError, match="gold lattices"):
        score_terms(model, std, decoder, ro, advantage_for(ro), copy.deepcopy(decoder))


def test_parse_args_unfreeze_contracts():
    base = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000"]
    latent = base + ["--arm", "latent", "--estimator", "score", "--initial-std", "0.1", "--think-slots", "8"]
    assert parse_args(latent + ["--train-encoder"]).train_encoder
    marginal = ["--reward", "marginal"]
    assert parse_args(latent).reward == "marginal"
    assert parse_args(latent + ["--reward", "exact"]).reward == "exact"
    assert parse_args(latent + marginal).reward == "marginal"
    assert parse_args(latent + ["--train-decoder"] + marginal).train_decoder
    both = parse_args(latent + ["--train-encoder", "--train-decoder"] + marginal)
    assert both.train_encoder and both.train_decoder
    for bad in (base + ["--arm", "token", "--estimator", "score", "--temperature", "1.0", "--train-encoder"],
                base + ["--arm", "latent", "--estimator", "sft", "--initial-std", "0.1", "--train-decoder"] + marginal,
                base + ["--arm", "token", "--estimator", "score", "--temperature", "1.0"] + marginal,
                latent + ["--train-decoder", "--reward", "exact"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


@pytest.mark.parametrize("extra", [["--mask-score"], ["--baseline", "critic", "--critic", "c"],
                                   ["--baseline", "loo_critic", "--critic", "c"]])
def test_marginal_reward_rejects_the_argmax_projections_credit(extra, capsys):
    """Every slot to the horizon carries E[R | z], and the critics fit the argmax projection."""
    latent = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000", "--arm", "latent", "--estimator", "score",
              "--initial-std", "0.1", "--reward", "marginal"]
    with pytest.raises(SystemExit):
        parse_args(latent + extra)
    assert "--reward marginal takes no --mask-score or critic baseline" in capsys.readouterr().err


def test_maxrl_terms_are_one_objective_on_the_integrated_coefficients(envs):  # noqa: F811
    """``--objective maxrl``'s wiring: the actor's advantage N a_i on every
    action and the decoder's -mean(N c_i E[R | z]) with c detached give
    (1 / G) sum over groups of sum_i (a_i S_i + c_i grad q_i): the
    prototype gradient is the weighted marginal's, and the latent actions'
    surrogate is the score with the per-row coefficient."""
    from postraining.latent_jepa.maxrl import maxrl_coefficients

    _, env = envs
    model, decoder = model_and_decoder()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2,
                     horizon=env.answer_lattice(PROMPTS, 2).horizon)
    ro, lattice = spelling_rollout(env, decoder, ro)
    behavior = copy.deepcopy(decoder)
    _, extra = policy_parameters("latent", copy.deepcopy(model), decoder, train_decoder=True)
    with torch.no_grad():
        q = expected_exact_match(behavior(ro.latents).float().log_softmax(-1), ro.valid, lattice)
    a, c, *_ = maxrl_coefficients(q, ro.group)
    valid = ro.actions()[3]
    advantage = (ro.group * a).float()[:, None].expand_as(valid)
    weight = (ro.group * c).float()
    terms = score_terms(model, std, decoder, ro, advantage, behavior, lattice, weight)
    (grad,) = torch.autograd.grad(terms["objective"], extra["decoder"])
    fresh = expected_exact_match(decoder(ro.latents).log_softmax(-1), ro.valid, lattice)
    (manual,) = torch.autograd.grad(-(weight * fresh.float()).mean(), extra["decoder"])
    torch.testing.assert_close(grad, manual)
    assert float(grad.norm()) > 1e-4
    plain = score_terms(model, std, decoder, ro, advantage)
    torch.testing.assert_close(terms["objective"] - plain["objective"], -(weight * fresh.float()).mean())
    # Every group's actor coefficients sum to zero (Algorithm 1's -1/N gate); the decoder's lie in [1, N - 1] / N.
    torch.testing.assert_close(a.view(-1, ro.group).sum(1), torch.zeros(len(a) // ro.group, dtype=torch.float64),
                               rtol=0, atol=1e-15)
    assert bool(((ro.group * c >= 1 - 1e-12) & (ro.group * c <= ro.group - 1 + 1e-12)).all())
