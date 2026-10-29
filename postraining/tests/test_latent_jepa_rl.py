"""Stage 4-5 contracts on DeepMind-style episodes (left-padded prompts of
different lengths): the environment, the padded critic, the actor terms of
every arm, the gate summary, and the scan's choice rule."""

from __future__ import annotations


import numpy as np
import pytest
import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.critic import BYTES, Critic, critic_loss
from postraining.latent_jepa.env import SumEnv, TextEnv
from postraining.latent_jepa.model import Decoder, LatentConfig, LatentModel, PrototypeDecoder, TokenLM
from postraining.latent_jepa.rl import (ACTOR_MODULES, Snapshot, candidate_tokens,
                                        candidate_values, estimator_agreement, group_advantage, score_advantage, lr_factor,
                                        latent_policy, latent_terms, parse_args, token_logits, token_terms,
                                        trajectory_mean)
from postraining.latent_jepa.task import SumTask
from postraining.tests.test_latent_jepa_text import SMALL, corpus, episodes, fake_corpus


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def env(tmp_path):
    return TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6)


def latent_model(seed=0):
    torch.manual_seed(seed)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = PrototypeDecoder(torch.nn.Parameter(model.prototypes.detach().clone(), requires_grad=False)).eval()
    return model, decoder


def fixed_std(model, scale=0.5):
    """A fresh std head: the state-independent component std ``scale``."""
    return P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, scale).requires_grad_(False)


def train_only(model, modules):
    model.requires_grad_(False)
    for name in modules:
        getattr(model, name).requires_grad_(True)


PROMPTS = episodes(["What is 1 + 22?", "Sort 3, 1.", "What is 7?"], ["23", "1, 3", "7"])


def test_pool_holds_gradable_answers_the_codec_and_budget_fit(tmp_path):
    root = fake_corpus(tmp_path / "c")
    env = TextEnv(corpus(root, slots=0), max_answer=6)
    train = env.corpus.splits["train"]
    keep = [i for i in range(len(train)) if train.gradable[i] and len(train.answer_ids[i]) + 1 <= 6]
    assert len(env.train) == len(keep) > 0 and all(env.train.gradable)
    tight = TextEnv(corpus(root, slots=0), max_answer=2)  # answers up to 198: three digits do not fit
    assert all(len(a) <= 1 for a in tight.train.answers)
    assert env.contract()["rl_pool"]["train_size"] == len(env.train)


def test_branching_at_zero_equals_independent_runs(env):
    model, decoder = latent_model()
    a = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(1), group=3)
    repeated = PROMPTS.select(np.repeat(np.arange(3), 3))
    b = env.rollout(model, decoder, repeated, noise_scale=0.5, generator=gen(1))
    assert torch.equal(a.tokens, b.tokens)
    torch.testing.assert_close(a.latents, b.latents)
    torch.testing.assert_close(a.prompt_latents, b.prompt_latents)
    assert torch.equal(a.prompt_valid, b.prompt_valid)


def test_forced_prefix_branches_after_it_with_common_random_numbers(env):
    model, decoder = latent_model()
    prefix = torch.randn(3, 2, 16, generator=gen(2))
    a = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(3), group=4, prefix=prefix)
    shifted = prefix.clone()
    shifted[:, -1] += 0.3
    b = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(3), group=4, prefix=shifted)
    assert torch.equal(a.latents[:, :2], prefix.repeat_interleave(4, 0))
    assert (a.noise[:, :2] == 0).all()
    w = min(a.noise.shape[1], b.noise.shape[1])
    assert torch.equal(a.noise[:, 2:w], b.noise[:, 2:w])
    z = a.latents.view(3, 4, *a.latents.shape[1:])
    assert (z[:, 1:, 2] != z[:, :1, 2]).any(-1).all()


def test_noise_at_decomposes_where_the_noise_acts(env):
    model, decoder = latent_model()
    runs = {at: env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(4), noise_at=at)
            for at in ("both", "decode", "feed")}
    # decode: fed latents are the means; feed: fed latents carry the noise.
    torch.testing.assert_close(runs["decode"].latents, runs["decode"].means)
    feed = runs["feed"]
    m = feed.valid
    torch.testing.assert_close(feed.latents[m], (feed.means + 0.5 * feed.noise)[m])
    torch.testing.assert_close(feed.tokens[:, 0], decoder(feed.means[:, 0]).argmax(-1))


def test_padded_critic_diagonal_matches_forward_and_isolates_own_latent(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(5))
    assert not ro.prompt_valid.all()  # prompts of different lengths: left padding
    critic = Critic.from_latent(model, 16, BYTES).double()
    z, key_valid, scored = ro.sequence()
    z = z.double()
    live = z.clone().requires_grad_(True)
    h = critic.diagonal(z, live, key_valid)
    full = critic(z, key_valid)
    torch.testing.assert_close(h[key_valid], full[key_valid])
    w = torch.randn_like(h)
    (h * w * key_valid[..., None]).sum().backward()
    for p in (ro.prompt_latents.shape[1] - 1, ro.prompt_latents.shape[1] + 1):
        zp = z.clone().requires_grad_(True)
        mask = torch.zeros(1, z.shape[1], 1, dtype=torch.double)
        mask[0, p] = 1
        out = critic(z + (zp - z) * mask, key_valid)
        (out[:, p] * w[:, p]).sum().backward()
        torch.testing.assert_close(live.grad[:, p], zp.grad[:, p])
    # Each row's critic outputs are those of its own unpadded sequence.
    for i in range(len(PROMPTS)):
        real = key_valid[i]
        torch.testing.assert_close(full[i, real], critic(z[i : i + 1, real])[0])
    loss = critic_loss(critic, z, key_valid, scored, env.reached(ro))
    assert torch.isfinite(loss)


def test_latent_policy_replays_the_rollout(env):
    model, decoder = latent_model()
    std = fixed_std(model)
    with torch.no_grad():
        std.head.weight.normal_(generator=gen(5))  # state-dependent
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    with torch.no_grad():
        mu, sigma = latent_policy(model, std, ro)
    torch.testing.assert_close(mu[ro.valid], ro.means[ro.valid], atol=1e-5, rtol=1e-5)
    # The recorded action is the one draw mu + sigma(h) * eps of the replayed state.
    torch.testing.assert_close(ro.latents[ro.valid], (mu + sigma * ro.noise)[ro.valid], atol=1e-5, rtol=1e-5)
    assert float(sigma[ro.valid].std()) > 0
    model.train()
    with pytest.raises(ValueError):
        latent_policy(model, std, ro)


@pytest.mark.parametrize("estimator", ["pathwise", "expected", "score", "sft"])
def test_latent_terms_start_at_zero_kl_and_train_only_the_actor(env, estimator):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(7), group=2)
    ro.rewards = torch.tensor([1.0, 0, 0, 0, 1, 1])
    critic = Critic.from_latent(model, 16, BYTES).eval().requires_grad_(False)
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    target = env.targets(PROMPTS, 2)
    gold = env.gold_sequences(PROMPTS, "cpu")
    candidates = candidate_tokens(decoder, old[0], 4)
    expected = (candidates, candidate_values(critic, ro, candidates, decoder.prototypes, target))
    terms = latent_terms(model, fixed_std(model), critic, decoder, ro, old, target, estimator, torch.ones_like(ro.valid), gold,
                         expected=expected)
    assert float(terms["kl"]) < 1e-12 and float(terms["flip_rate"]) == 0
    (terms["objective"] + terms["kl"]).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
    assert model.embed.weight.grad is None and model.prototypes.grad is None
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None for p in critic.parameters())


def test_score_surrogate_is_the_score_function_at_the_first_epoch(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(8), group=2)
    ro.rewards = torch.tensor([1.0, 0, 1, 1, 0, 1])
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    terms = latent_terms(model, fixed_std(model), None, decoder, ro, old, None, "score", torch.ones_like(ro.valid))
    grads = torch.autograd.grad(terms["objective"], list(model.mu_proj.parameters()))
    mu = latent_policy(model, fixed_std(model), ro)[0]
    log_density = -0.5 * ((ro.latents - mu) / 0.5).square().sum(-1)
    adv = group_advantage(ro.rewards, 2)
    reference = trajectory_mean(-(adv[:, None] * log_density), ro.valid)
    for g, r in zip(grads, torch.autograd.grad(reference, list(model.mu_proj.parameters()))):
        torch.testing.assert_close(g, r, atol=1e-6, rtol=1e-4)
    # Uniform groups: no signal.
    ro.rewards = torch.tensor([1.0, 1, 0, 0, 1, 1])
    terms = latent_terms(model, fixed_std(model), None, decoder, ro, old, None, "score", torch.ones_like(ro.valid))
    assert float(terms["objective"].detach()) == 0


def test_latent_kl_is_the_gaussian_kl(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(9))
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
        shift = 0.1 * torch.randn(16, generator=gen(10))
        terms = latent_terms(model, fixed_std(model), None, decoder, ro, (old[0] - shift, old[1]), None, "score", torch.ones_like(ro.valid))
    torch.testing.assert_close(float(terms["kl"]), float(0.5 * (shift / 0.5).square().sum()), rtol=1e-5, atol=0)


def test_gold_sequences_target_exactly_the_answer_and_its_end(env):
    tokens, key_valid, targets = env.gold_sequences(PROMPTS, "cpu")
    for i in range(len(PROMPTS)):
        real = tokens[i][key_valid[i]].tolist()
        assert real == PROMPTS.prompt(i, 0) + env.gold_tokens(PROMPTS.select([i]))[0]
        predicted = tokens[i, 1:][targets[i]].tolist()
        assert predicted == [*PROMPTS.answer_ids[i].tolist(), V.END_ANSWER]


def test_token_policy_replays_the_rollout_and_its_terms_start_on_policy(env):
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    greedy = env.token_rollout(lm, PROMPTS)
    logits = token_logits(lm, greedy, 1.0)
    assert torch.equal(logits.argmax(-1)[greedy.valid], greedy.tokens[greedy.valid])
    ro = env.token_rollout(lm, PROMPTS, temperature=1.0, generator=gen(11), group=2)
    ro.rewards = torch.tensor([1.0, 0, 0, 1, 1, 1])
    train_only(lm, ACTOR_MODULES["token"])
    with torch.no_grad():
        old = token_logits(lm, ro, 1.0).log_softmax(-1)
    for estimator in ("score", "sft"):
        lm.zero_grad()
        terms = token_terms(lm, ro, old, 1.0, estimator, env.gold_sequences(PROMPTS, "cpu"))
        assert float(terms["kl"]) < 1e-6
        (terms["objective"] + terms["kl"]).backward()
        assert lm.embed.weight.grad is None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lm.body.parameters())


def test_text_roles_leave_room_to_branch(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=2.0, generator=gen(12), group=4)
    pos = env.role_positions(ro, gen(13))
    for role, slots in pos.items():
        for r, t in enumerate(slots.tolist()):
            if t >= 0:
                assert ro.valid[r, t + 1] and ro.tokens[r, t] != V.END_ANSWER
                assert role != "first" or t == 0
                assert role != "later" or t >= 1


def test_recoverable_is_exact_prefix_for_text_and_no_answer_for_sums(env):
    gold = [1, 2, 3, env.vocab.end_answer]
    assert env.recoverable([1, 2], gold) and not env.recoverable([1, 3], gold)
    assert not env.recoverable([], gold[:-1])  # complete gold_tokens contract includes the terminator
    from postraining.latent_jepa.task import ANSWER, THINK
    sums = SumEnv(SumTask(), None)  # this metadata predicate does not consume pretraining data
    assert sums.recoverable([THINK, 4], [THINK, 5]) and not sums.recoverable([THINK, ANSWER], [THINK, ANSWER])


def test_gold_support_uses_only_the_fixed_decoded_past(env):
    from dataclasses import replace
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(9), group=1)
    end, pad = env.vocab.end_answer, env.vocab.pad
    rows = [[ord("2"), ord("3"), end, pad],  # gold "23": every slot's past is a gold prefix
            [ord("1"), ord("3"), ord(","), end],  # gold "1, 3": slot 1 leaves the prefix, slot 2 no longer has it
            [V.SLOT, ord("7"), end, pad]]  # gold "7": a special token in the past rules gold out
    valid = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    ro = replace(ro, tokens=torch.tensor(rows), valid=valid)
    assert env.gold_support(ro).tolist() == [[True, True, True, False],
                                             [True, True, False, False],
                                             [True, False, False, False]]


def test_support_mask_removes_exactly_the_masked_pathwise_slots(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(10), group=2)
    critic = Critic.from_latent(model, 16, BYTES).eval().requires_grad_(False)
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    target, region = env.targets(PROMPTS, 2), torch.ones_like(ro.valid)

    def objective(support):
        return latent_terms(model, fixed_std(model), critic, decoder, ro, old, target, "pathwise", region, support=support)["objective"]

    torch.testing.assert_close(objective(torch.ones_like(ro.valid)), objective(None))
    nothing = objective(torch.zeros_like(ro.valid))
    assert float(nothing) == 0 and not nothing.requires_grad or all(
        g is None or not g.any() for g in torch.autograd.grad(nothing, list(model.predictor.parameters()),
                                                            allow_unused=True))
    params = [p for name in ACTOR_MODULES["latent"] for p in getattr(model, name).parameters()]
    support = env.gold_support(ro)

    def agreement():
        return estimator_agreement(objective(support), params,
                                   lambda estimator, mask: latent_terms(model, fixed_std(model), critic, decoder, ro, old, target,
                                                                        estimator, region, None, mask)["objective"],
                                   support)

    ro.rewards = torch.zeros(6)  # no mixed group: the score gradient is exactly zero, so no cosine
    assert set(agreement()) == {"debug/cos_pathwise_unmasked"}
    ro.rewards = torch.tensor([1.0, 0, 0, 0, 1, 1])
    out = agreement()
    assert set(out) == {"debug/cos_pathwise_score", "debug/cos_pathwise_unmasked"}
    assert all(-1 <= v <= 1 for v in out.values())


def test_per_row_forcing_holds_each_rows_own_prefix_then_runs_free(env):
    model, decoder = latent_model()
    plain = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(11))
    prefix = torch.randn(3, 3, 16, generator=gen(12))
    # Forcing nothing is the plain run, noise draws included.
    none = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(11), prefix=prefix,
                       forced=torch.zeros(3, dtype=torch.long))
    assert torch.equal(none.tokens, plain.tokens)
    torch.testing.assert_close(none.latents, plain.latents)
    forced = torch.tensor([0, 1, 3])
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(11), prefix=prefix, forced=forced)
    for b, n in enumerate(forced.tolist()):
        torch.testing.assert_close(ro.latents[b, :n], prefix[b, :n])
        assert (ro.noise[b, :n] == 0).all() and ro.valid[b, : n + 1].all()
        assert ro.tokens[b, :n].tolist() == decoder(prefix[b, :n]).argmax(-1).tolist()
    # Row by row it is the shared-prefix branch of that row alone (noise-free, so no draws differ).
    for b, n in enumerate(forced.tolist()):
        one = PROMPTS.select(np.array([b]))
        alone = env.rollout(model, decoder, one, prefix=prefix[b : b + 1, :n] if n else None)
        both = env.rollout(model, decoder, PROMPTS, prefix=prefix, forced=forced)
        w = int(alone.valid.sum())
        assert both.tokens[b, :w].tolist() == alone.tokens[0, :w].tolist() and int(both.valid[b].sum()) == w
    with pytest.raises(ValueError):
        env.rollout(model, decoder, PROMPTS, prefix=prefix, forced=forced, group=2)
    with pytest.raises(ValueError):
        env.rollout(model, decoder, PROMPTS, prefix=prefix, forced=torch.tensor([0, 0, 6]))


def test_candidate_values_are_the_critic_at_each_candidates_prototype(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(13), group=2)
    critic = Critic.from_latent(model, 16, BYTES).eval()
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    target = env.targets(PROMPTS, 2)
    candidates = candidate_tokens(decoder, old[0], 3)
    assert torch.equal(candidates[..., 0], decoder(old[0]).argmax(-1))
    values = candidate_values(critic, ro, candidates, decoder.prototypes, target)
    z, key_valid, _ = ro.sequence()
    plen = ro.prompt_latents.shape[1]
    for b, t, j in [(0, 0, 0), (1, 1, 2), (4, 0, 1)]:
        swapped = z.clone()
        swapped[b, plen + t] = decoder.prototypes[candidates[b, t, j]]
        with torch.no_grad():
            h = critic(swapped, key_valid)[b, plen + t]
            want = critic.log_prob(h, target[b]).exp()
        torch.testing.assert_close(values[b, t, j], want, atol=1e-5, rtol=1e-4)


def test_expected_objective_needs_no_baseline_and_follows_the_best_candidate(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(14), group=2)
    critic = Critic.from_latent(model, 16, BYTES).eval().requires_grad_(False)
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    target, region = env.targets(PROMPTS, 2), torch.ones_like(ro.valid)
    candidates = candidate_tokens(decoder, old[0], 4)
    params = list(model.predictor.parameters())

    def grads(values):
        objective = latent_terms(model, fixed_std(model), critic, decoder, ro, old, target, "expected", region,
                                 expected=(candidates, values))["objective"]
        return torch.cat([g.flatten() for g in torch.autograd.grad(objective, params)])

    values = torch.rand(candidates.shape, generator=gen(15))
    # A per-slot constant shift of every candidate's value changes nothing.
    torch.testing.assert_close(grads(values), grads(values + torch.rand(candidates.shape[:2], generator=gen(16))[..., None]))
    # One step along the gradient raises the probability of each slot's best candidate.
    best = torch.zeros_like(values)
    best[..., 1] = 1
    g = grads(best)
    with torch.no_grad():
        before = decoder(latent_policy(model, fixed_std(model), ro)[0]).gather(-1, candidates).softmax(-1)[..., 1]
        offset = 0
        for p in params:
            p -= 1e-3 * g[offset : offset + p.numel()].view_as(p)
            offset += p.numel()
        after = decoder(latent_policy(model, fixed_std(model), ro)[0]).gather(-1, candidates).softmax(-1)[..., 1]
    assert float(trajectory_mean(after - before, ro.valid)) > 0


def test_score_baselines_are_action_independent_and_reduce_to_the_group_mean():
    rewards = torch.tensor([1.0, 0, 0, 1, 0, 0, 0, 0])
    values = torch.rand(8, 5, generator=gen(23))
    values[:4, 0], values[4:, 0] = 0.4, 0.1  # V_0 is the prompt's, shared by its group
    group = score_advantage(rewards, 4, "group", None, 3)
    torch.testing.assert_close(group, group_advantage(rewards, 4)[:, None].expand(-1, 3))
    loo = score_advantage(rewards, 4, "loo", None, 3)
    assert loo[0, 0] == pytest.approx(1 - 1 / 3) and loo[1, 0] == pytest.approx(-2 / 3)
    torch.testing.assert_close(loo, group * 4 / 3)  # leave-one-out = the group mean's (G-1)/G scale undone
    torch.testing.assert_close(score_advantage(rewards, 4, "critic", values, 3), rewards[:, None] - values[:, :3])
    both = score_advantage(rewards, 4, "loo_critic", values, 3)
    torch.testing.assert_close(both, loo - (values[:, :3] - values[:, :1]))
    # A row's baseline never sees its own reward or its own action at that slot.
    flipped = rewards.clone()
    flipped[0] = 0
    for b in ("loo", "loo_critic"):
        torch.testing.assert_close(score_advantage(flipped, 4, b, values, 3)[0] - flipped[0],
                                   score_advantage(rewards, 4, b, values, 3)[0] - rewards[0])


def test_score_baseline_gradients_match_in_expectation_and_the_mask_drops_slots(env):
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(24), group=2)
    ro.rewards = torch.tensor([1.0, 0, 0, 0, 1, 1])
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, fixed_std(model), ro)
    target, region = env.targets(PROMPTS, 2), torch.ones_like(ro.valid)
    width = ro.valid.shape[1]
    params = list(model.predictor.parameters())

    def grad(advantage=None, support=None):
        objective = latent_terms(model, fixed_std(model), None, decoder, ro, old, target, "score", region, support=support,
                                 advantage=advantage)["objective"]
        return torch.cat([g.flatten() for g in torch.autograd.grad(objective, params)])

    # Explicit group advantages are the default path.
    torch.testing.assert_close(grad(score_advantage(ro.rewards, 2, "group", None, width)), grad())
    nothing = torch.zeros_like(ro.valid)
    assert not grad(support=nothing).any()


def test_rl_arguments_bind_the_baselines():
    base = ["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score", "--initial-std", "0.1",
            "--plan-size", "768000"]
    # The latent score estimator's default reward is E[R | z]; the argmax-support options take the exact one.
    assert parse_args(base).reward == "marginal"
    # MaxRL is the score estimator's default; the other baselines and --mask-score are the expected objective's,
    # the GRPO-style control, opted into explicitly.
    assert parse_args(base).objective == "maxrl"
    expected = ["--objective", "expected"]
    assert parse_args(base + expected + ["--baseline", "loo", "--mask-score", "--reward", "exact"]).baseline == "loo"
    assert parse_args(base + expected + ["--baseline", "loo_critic", "--critic", "c", "--reward", "exact"]
                      ).critic is not None
    # The answer-channel ablations alone resolve to the contract they were measured on (rl.ABLATION_CONTRACT).
    for ablation in (["--mask-score"], ["--baseline", "loo_critic", "--critic", "c"]):
        args = parse_args(base + ablation)
        assert (args.objective, args.reward) == ("expected", "exact")
    for bad in (["--baseline", "loo"], ["--mask-score", "--objective", "maxrl"],
                ["--mask-score", "--reward", "marginal"],
                ["--baseline", "loo_critic", "--critic", "c", "--objective", "maxrl"],
                expected + ["--baseline", "loo", "--mask-score", "--reward", "marginal"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad)
    for bad in (["--baseline", "critic"], ["--critic", "c"], ["--estimator", "pathwise", "--critic", "c",
                                                             "--baseline", "loo"],
                # The expected arm's branch rollouts are extra sampling; it is not a training arm.
                ["--estimator", "expected", "--critic", "c"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad)


def test_rl_arguments_bind_the_plan_and_the_ungated_critic():
    base = ["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score", "--initial-std", "0.1",
            "--iters", "10", "--prompts", "4"]
    assert parse_args(base + ["--plan-size", "40"]).plan_size == 40
    assert parse_args(base + ["--plan-size", "37"]).plan_size == 37  # the tenth batch is partial
    with pytest.raises(SystemExit):
        parse_args(base + ["--plan-size", "36"])  # nine batches
    with pytest.raises(SystemExit):
        parse_args(base + ["--ungated-critic", "--plan-size", "40"])
    # By default one pass over every eligible question; main resolves --iters from the plan.
    assert (parse_args(base).plan_size, parse_args(base[:-4]).iters) == (None, None)
    for window in ("-250", "300"):
        with pytest.raises(SystemExit):
            parse_args(base + ["--plateau-window", window])  # a multiple of --bench-every (250)
    args = parse_args(base + ["--plan-size", "40"])
    assert (args.group, args.actor_epochs, args.replay) == (16, 1, 1)  # main's 16 attempts, one update per pool
    with pytest.raises(SystemExit):
        parse_args(base + ["--plan-size", "40", "--temperature", "1"])


def test_lr_factor_aims_the_quadratic_kl_at_the_target():
    assert lr_factor(0.08, 0.02, 0.5, 2.0) == pytest.approx(0.5)
    assert lr_factor(2.0, 0.02, 0.01, 0.5) == pytest.approx(0.1)
    assert lr_factor(0.0, 0.02, 0.5, 2.0) == 2.0 and lr_factor(1e-6, 0.02, 0.5, 2.0) == 2.0


def test_snapshot_undoes_a_step_but_keeps_the_new_learning_rate():
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 4)
    params = list(lin.parameters())
    opt = torch.optim.AdamW([{"params": params[:1], "lr": 1e-2}, {"params": params[1:], "lr": 3e-4}])
    lin(torch.randn(3, 4)).sum().backward()
    opt.step()
    before = [p.detach().clone() for p in params]
    state = {k: v.clone() for k, v in opt.state[params[0]].items()}
    snap = Snapshot(params, opt)
    lin(torch.randn(3, 4)).square().sum().backward()
    opt.step()
    opt.param_groups[0]["lr"] = 1e-4
    snap.restore(params, opt)
    assert all(torch.equal(p, q) for p, q in zip(params, before))
    assert all(torch.equal(opt.state[params[0]][k], v) for k, v in state.items())
    assert opt.param_groups[0]["lr"] == 1e-4 and opt.param_groups[1]["lr"] == 3e-4


def test_own_wrong_prefers_the_policys_most_frequent_wrong_answer():
    from postraining.latent_jepa.gate import own_wrong

    assert own_wrong(["7", "8", "8", None, "5"], "5", "x") == "8"
    assert own_wrong(["5", None], "5", "x") == "x"


def test_gate_summary_needs_a_specific_absolute_gain_on_recoverable_prefixes():
    from postraining.latent_jepa.gate import summarize

    roles = ("first", "later")

    def records(gain_grad, gain_wrong, gain_rand, informative=True, own=0.1, recoverable=True, seed=0):
        g = torch.Generator().manual_seed(seed)
        out = []
        for prompt in range(40):
            for role in roles:
                for eps in (0.5, 1.0):
                    base = 0.0 if prompt % 2 else 0.3
                    for d in ["grad", "wrong", "mean", "oracle"] + [f"rand{i}" for i in range(4)]:
                        gain = {"grad": gain_grad, "wrong": gain_wrong}.get(d, gain_rand)
                        dr = gain + 0.05 * float(torch.randn(1, generator=g))
                        dp = dr + 0.02 * float(torch.randn(1, generator=g)) if informative else \
                            float(torch.randn(1, generator=g))
                        out.append({"prompt": prompt, "role": role, "t": 0 if role == "first" else 2, "eps": eps,
                                    "dir": d, "recoverable": recoverable, "base_reach": base, "d_reach": dr,
                                    "d_reach_wrong": own + 0.02 * float(torch.randn(1, generator=g)), "d_p": dp})
        return out

    ok = summarize(records(0.2, 0.0, 0.0), roles, roles)
    assert ok["pass"] and ok["unreached"]["n"] > 0 and "vs_oracle" in ok["all"]
    assert not summarize(records(-0.05, -0.2, -0.2), roles, roles)["pass"]
    assert not summarize(records(0.2, 0.2, 0.0), roles, roles)["pass"]
    assert not summarize(records(0.2, 0.0, 0.0, informative=False), roles, roles)["pass"]
    # The wrong-answer direction must move its own answer: else the critic has no answer specificity.
    assert not summarize(records(0.2, 0.0, 0.0, own=0.0), roles, roles)["pass"]
    # Unreached prefixes count only where the gold answer is still reachable.
    unrecoverable = summarize(records(0.2, 0.0, 0.0, recoverable=False), roles, roles)
    assert unrecoverable["unreached"]["n"] == 0 and not unrecoverable["pass"]


def test_scan_choice_rule():
    from postraining.latent_jepa.scan import choose, group_stats, paired

    stats = group_stats(torch.tensor([1.0, 0, 1, 1, 0, 0, 0, 0]), ["1", None, "1", "1", "2", "2", "2", "2"], 4)
    assert stats["accuracy"] == 0.375 and stats["valid"] == 7 / 8 and stats["mixed"] == 0.5
    assert stats["signal"] == pytest.approx((0.75 * 0.25 + 0) / 2)
    def setting(valid, signal, lower):
        return {"train": {"valid": valid, "signal": signal, "vs_s0": {"lower95": lower}}}

    settings = {"s0.05": setting(1.0, 0.05, 0.0), "s0.1": setting(0.99, 0.1, -0.01), "s0.2": setting(0.9, 0.2, 0.0),
                "s0.3": setting(1.0, 0.3, -0.2)}
    assert choose(settings, list(settings), 0.95, 0.05, "s0") == "s0.1"
    # Invalid output or a real accuracy loss disqualifies a setting, however much signal it shows.
    assert choose(settings, ["s0.2", "s0.3"], 0.95, 0.05, "s0") is None
    tied = {"s0.05": setting(1.0, 0.1, 0.0), "s0.1": setting(1.0, 0.1, 0.0)}
    assert choose(tied, list(tied), 0.95, 0.05, "s0") == "s0.05"
    p = paired(torch.ones(50), torch.zeros(50))
    assert p["diff"] == 1 and p["lower95"] == 1


def test_ranks_average_ties_and_constant_strata_carry_no_ranking():
    from postraining.latent_jepa.gate import ranks, summarize

    assert ranks(torch.tensor([3.0, 1, 3, 2])).tolist() == [2.5, 0, 2.5, 1]
    roles = ("first",)
    out = []
    for prompt in range(20):
        for d in ["grad", "wrong", "rand0"]:
            # Every direction leaves reach unchanged: nothing to rank, whatever d_p says.
            out.append({"prompt": prompt, "role": "first", "t": 0, "eps": 1.0, "dir": d, "recoverable": True,
                        "base_reach": 0.0, "d_reach": 0.0, "d_reach_wrong": 0.0,
                        "d_p": {"grad": 1.0, "wrong": 0.5, "rand0": 0.0}[d]})
    s = summarize(out, roles, roles)
    assert s["all"]["ranked_n"] == 0 and not s["pass"]
