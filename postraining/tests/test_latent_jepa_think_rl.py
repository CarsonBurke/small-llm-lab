"""Free thinking slots in RL (``rl.py --think-slots``): the latent arm's
thoughts are single-draw Gaussian actions fed back undecoded, the token
arm's are sampled text tokens; both replay exactly, credit every action,
and the value control variate keeps the score estimator unbiased."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.critic import sequence
from postraining.latent_jepa.model import TokenLM, padded_layout
from postraining.latent_jepa.rl import (ACTOR_MODULES, REPORT_SAMPLES, attempt_view, bench_attempts, decide,
                                        group_advantage, latent_policy, latent_terms, parse_args, report_problems,
                                        rollout_capture, think_ids, token_actions, token_logits, token_terms,
                                        trajectory_mean, value_advantage)
from postraining.latent_jepa.text import Episodes, think_columns
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model, train_only
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

K = 3


@pytest.fixture
def envs(tmp_path):
    c = corpus(fake_corpus(tmp_path / "c"), slots=0)
    return TextEnv(c, max_answer=6), TextEnv(c, max_answer=6, think=K)


def varied_std(model):
    std = fixed_std(model)
    with torch.no_grad():
        std.head.weight.normal_(generator=gen(5))  # state-dependent
    return std


def test_think_env_contract_and_prompts(envs, tmp_path):
    plain, think = envs
    assert think.slots == K and "think" not in plain.contract() and think.contract()["think"] == {"slots": K}
    assert all(PROMPTS.prompt(i, K)[-K - 3:] == [V.THINK, *[V.SLOT] * K, V.END_THINK, V.ANSWER]
               for i in range(len(PROMPTS)))
    with pytest.raises(ValueError):
        TextEnv(corpus(fake_corpus(tmp_path / "s"), slots=2), think=1)


def test_latent_thoughts_are_drawn_fed_back_and_replayed(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    cols = think_columns(ro.prompt_latents.shape[1], K)
    actions, means, noise, valid = ro.actions()
    assert ro.think == K and actions.shape[1] == K + ro.latents.shape[1] and valid[:, :K].all()
    assert torch.equal(actions[:, :K], ro.prompt_latents[:, cols])
    with torch.no_grad():
        mu, sigma, h = latent_policy(model, std, ro, states=True)
    assert h.shape[:2] == valid.shape
    # The replay reproduces every action's mean, and each action is its one draw.
    torch.testing.assert_close(mu[valid], means[valid], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actions[valid], (mu + sigma * noise)[valid], atol=1e-5, rtol=1e-5)
    # The two attempts at a prompt think differently, from the same first state.
    t = actions[:, :K].view(len(PROMPTS), 2, K, -1)
    assert (t[:, 0] != t[:, 1]).any(-1).all()
    torch.testing.assert_close(means[0::2, 0], means[1::2, 0])
    # The thoughts are read: a different thought changes the answer's first mean.
    other = ro.prompt_latents.clone()
    other[:, cols.stop - 1] += 1.0
    ro2 = type(ro)(**{**ro.__dict__, "prompt_latents": other})
    with torch.no_grad():
        assert (latent_policy(model, std, ro2)[0][:, K] - mu[:, K]).abs().amax() > 1e-4


def test_latent_group_expansion_equals_independent_runs(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    a = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(1), group=3)
    b = env.rollout(model, decoder, PROMPTS.select(np.repeat(np.arange(3), 3)), std=std, generator=gen(1))
    assert torch.equal(a.tokens, b.tokens)
    torch.testing.assert_close(a.prompt_latents, b.prompt_latents)
    torch.testing.assert_close(a.think_noise, b.think_noise)


def test_latent_deterministic_thoughts_are_the_means(envs):
    _, env = envs
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS)
    actions, means, noise, _ = ro.actions()
    assert (noise == 0).all() and torch.equal(actions[:, :K], means[:, :K])


def test_latent_think_score_terms_credit_thoughts(envs):
    _, env = envs
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    ro.rewards = torch.tensor([1.0, 0, 1, 1, 0, 1])
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    actions, _, _, valid = ro.actions()
    region = torch.ones_like(valid)
    terms = latent_terms(model, std, None, decoder, ro, old, None, "score", region)
    assert float(terms["kl"]) < 1e-12 and float(terms["flip_rate"]) == 0
    params = list(model.mu_proj.parameters())
    grads = torch.autograd.grad(terms["objective"], params)
    mu = latent_policy(model, std, ro)[0]
    log_density = -0.5 * ((actions - mu) / 0.5).square().sum(-1)
    reference = trajectory_mean(-(group_advantage(ro.rewards, 2)[:, None] * log_density), valid)
    for g, r in zip(grads, torch.autograd.grad(reference, params)):
        torch.testing.assert_close(g, r, atol=1e-6, rtol=1e-4)
    # The thoughts alone carry part of that gradient.
    only = region.clone()
    only[:, K:] = False
    thought_grad = torch.autograd.grad(latent_terms(model, std, None, decoder, ro, old, None, "score",
                                                    only)["objective"], params)
    assert any(g.abs().sum() > 0 for g in thought_grad)


def test_token_thoughts_are_text_and_replayed(envs):
    _, env = envs
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    greedy = env.token_rollout(lm, PROMPTS)
    actions, valid = token_actions(greedy)
    logits = token_logits(lm, greedy, 1.0)
    assert actions.shape[1] == K + greedy.tokens.shape[1]
    assert torch.equal(logits.argmax(-1)[valid], actions[valid])
    ro = env.token_rollout(lm, PROMPTS, temperature=1.0, generator=gen(11), group=2)
    actions, valid = token_actions(ro)
    assert (actions[:, :K] < BYTES_TEXT).all() and ro.prompt_tokens[:, -2].eq(V.END_THINK).all()
    assert think_ids(ro) == actions[:, :K].tolist()
    with torch.no_grad():
        old, states = token_logits(lm, ro, 1.0, states=True)
        old = old.log_softmax(-1)
    assert states.shape[:2] == valid.shape
    # The thinking positions put no mass on specials.
    assert float(old[:, :K, BYTES_TEXT:].exp().sum()) == 0
    ro.rewards = torch.tensor([1.0, 0, 0, 1, 1, 1])
    train_only(lm, ACTOR_MODULES["token"])
    terms = token_terms(lm, ro, old, 1.0, "score")
    assert float(terms["kl"]) < 1e-6
    terms["objective"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lm.body.parameters())


def test_token_think_mask_survives_low_temperature(envs):
    _, env = envs
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    ro = env.token_rollout(lm, PROMPTS, temperature=0.5, generator=gen(12), group=2)
    with torch.no_grad():
        logp = token_logits(lm, ro, 0.5).log_softmax(-1)
    assert torch.isfinite(logp).all()
    assert torch.isfinite((logp.exp() * logp).sum(-1)).all()


BYTES_TEXT = V.Bytes().text_ids


def test_value_advantage_is_leave_one_out_plus_an_action_independent_change():
    rewards = torch.tensor([1.0, 0, 0, 1, 1, 1, 0, 0])
    values = torch.rand(8, 5, generator=gen(0))
    values[:, 0] = values[0::1, 0].view(-1, 4)[:, :1].repeat_interleave(4, 0)[:, 0]
    adv, change, loo = value_advantage(rewards, 4, values, 0.7)
    assert (change[:, 0] == 0).all()
    torch.testing.assert_close(adv, loo - 0.7 * change)
    g = rewards.view(-1, 4)
    torch.testing.assert_close(loo[:, 0], rewards - ((g.sum(1, keepdim=True) - g) / 3).reshape(-1))
    # A row's own reward enters its advantage with coefficient exactly 1 (its baseline never sees it).
    flipped = rewards.clone()
    flipped[0] = 0
    torch.testing.assert_close(value_advantage(flipped, 4, values, 0.7)[0][0] - flipped[0], adv[0] - rewards[0])


def test_fresh_value_head_gives_the_leave_one_out_baseline():
    head = P.ActionValue(32, 16, seed=3)
    h = torch.randn(8, 5, 32, generator=gen(1))
    assert torch.equal(head(h), torch.zeros(8, 5))
    rewards = torch.tensor([1.0, 0, 0, 1, 1, 1, 0, 0])
    adv, change, loo = value_advantage(rewards, 4, head(h).sigmoid(), 2.0)
    assert (change == 0).all() and torch.equal(adv, loo.expand_as(adv))
    # Construction does not touch the global RNG.
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    P.ActionValue(32, 16, seed=3)
    assert torch.equal(torch.rand(3), a)


def test_parse_args_think_contracts():
    base = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000"]
    latent = base + ["--arm", "latent", "--estimator", "score", "--initial-std", "0.1"]
    token = base + ["--arm", "token", "--estimator", "score", "--temperature", "1.0"]
    expected = ["--objective", "expected"]
    assert parse_args(latent + expected + ["--think-slots", "8", "--baseline", "value"]).think_slots == 8
    assert parse_args(token + expected + ["--think-slots", "8", "--baseline", "value"]).baseline == "value"
    # Both score arms default to MaxRL; the value baseline is the expected objective's.
    assert parse_args(latent + ["--think-slots", "8"]).objective == parse_args(token).objective == "maxrl"
    assert parse_args(base + ["--arm", "latent", "--estimator", "sft", "--initial-std", "0.1", "--think-slots", "8"]).think_slots == 8
    for bad in (latent + ["--think-slots", "8", "--baseline", "value"], token + ["--baseline", "value"],
                latent + expected + ["--think-slots", "8", "--mask-score"],
                latent + ["--think-slots", "8", "--credit-region", "think"],
                token + ["--baseline", "loo"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_latent_forced_latents_are_the_zero_slot_encodings(envs):
    plain, env = envs
    model, decoder = latent_model()
    a, b = plain.rollout(model, decoder, PROMPTS), env.rollout(model, decoder, PROMPTS)
    cols = think_columns(b.prompt_latents.shape[1], K)
    forced = torch.cat([b.prompt_latents[:, :cols.start], b.prompt_latents[:, cols.stop:]], 1)
    torch.testing.assert_close(forced, a.prompt_latents)
    # The SLOT embedding never reaches the encoder: changing it changes nothing.
    with torch.no_grad():
        model.embed.weight[V.SLOT] += 5.0
    torch.testing.assert_close(env.rollout(model, decoder, PROMPTS).prompt_latents, b.prompt_latents)


def test_kl_split_reports_thoughts_and_answers(envs):
    _, env = envs
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    with torch.no_grad():
        mu, sigma = latent_policy(model, std, ro)
        shift = torch.zeros_like(mu)
        shift[:, :K] = 0.1
        terms = latent_terms(model, std, None, decoder, ro, (mu - shift, sigma), None, "score",
                             torch.ones_like(ro.actions()[3]))
    assert float(terms["kl_think"]) > 0 and float(terms["kl_answer"]) < 1e-10


def test_value_baseline_rejects_mask_score():
    base = ["--run-dir", "r", "--pretrain", "p", "--plan-size", "768000", "--arm", "latent", "--estimator", "score",
            "--initial-std", "0.1", "--baseline", "value", "--mask-score"]
    with pytest.raises(SystemExit):
        parse_args(base)


def stream_html(page: str) -> list[str]:
    """Each rendered stream's inner HTML (streams hold only spans)."""
    return [part.split("</div>", 1)[0] for part in page.split('<div class="stream">')[1:]]


def test_latent_report_shows_projections_apart_from_the_stream(envs, tmp_path):
    from postraining.rollout_report import write_rollout_samples

    _, env = envs
    model, decoder = latent_model()
    ro = env.rollout(model, decoder, PROMPTS, std=varied_std(model), generator=gen(6), group=2)
    payload = rollout_capture(5, 6, ro, PROMPTS, decoder)
    projected = think_ids(ro, decoder)
    for sample in payload["samples"]:
        segments = sample["emitted_segments"]
        head = [(s["kind"], s.get("role"), s.get("source")) for s in segments[:4]]
        # The stream: forced <think>, one chip for the undecoded latents, forced </think> <answer>.
        assert head == [("special", "think_open", "prefix"), ("special", "latent", "policy"),
                        ("special", "think_close", "prefix"), ("special", "answer_open", "prefix")]
        assert segments[1]["text"] == f"{K} latent thoughts"
        assert all(s["kind"] != "prefix" for s in segments[4:])
        assert len(sample["latent_projection"]) == K
    # A row's view: its projections are the decoder's argmax readings, and it counts answer tokens only.
    emitted = ro.tokens[0][ro.valid[0]].tolist()
    view = attempt_view(PROMPTS.vocab, emitted, projected[0], latent=True)
    assert view["latent_projection"] == [PROMPTS.vocab.render([i]) for i in projected[0]]
    assert view["emitted_token_count"] == len(emitted)
    assert view["emitted_text"] == PROMPTS.vocab.render(emitted)
    segments = attempt_view(PROMPTS.vocab, emitted, projected[0], latent=True, forced_slots=2)["emitted_segments"]
    assert [x.get("role") for x in segments[:5]] == ["think_open", "special", "special", "latent", "think_close"]
    page = write_rollout_samples(tmp_path, payload).read_text()
    streams = stream_html(page)
    # One square per thought in each stream, counted from latent_projection.
    assert streams and all(s.count('class="tok-latent-thought"') == K and "<li>" not in s for s in streams)
    assert page.count('class="projection"') == len(payload["samples"])
    assert "argmax projections, not generated text" in page and "a vector fed back undecoded, not text" in page


def test_token_report_shows_generated_thoughts_in_the_stream(envs):
    _, env = envs
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 64).eval()
    ro = env.token_rollout(lm, PROMPTS, temperature=1.0, generator=gen(11), group=2)
    payload = rollout_capture(5, 6, ro, PROMPTS)
    thoughts = think_ids(ro)
    for sample in payload["samples"]:
        segments = sample["emitted_segments"]
        roles = [s.get("role") for s in segments]
        assert "latent" not in roles and "latent_projection" not in sample
        inside = segments[1:roles.index("think_close")]
        assert inside and all(s["kind"] == "text" for s in inside)  # thought ids are text ids
        assert segments[0]["source"] == "prefix" and segments[roles.index("think_close")]["source"] == "prefix"
    # A row's view: its generated thoughts as text in the stream, counted with its answer tokens.
    emitted = ro.tokens[0][ro.valid[0]].tolist()
    view = attempt_view(PROMPTS.vocab, emitted, thoughts[0], latent=False)
    assert view["emitted_token_count"] == K + len(emitted)
    assert view["emitted_text"] == PROMPTS.vocab.render(thoughts[0] + emitted)
    assert "".join(x["text"] for x in view["emitted_segments"]) == (
        "<think>" + PROMPTS.vocab.render(thoughts[0]) + "</think><answer>" + PROMPTS.vocab.render(emitted))


@pytest.mark.parametrize("chunk", [256, 2])
def test_bench_report_shows_one_problem_per_module_with_complete_outcomes(envs, tmp_path, monkeypatch, chunk):
    from postraining.benchmark_report import write_benchmark_report

    _, env = envs
    model, decoder = latent_model()
    frame = pd.DataFrame({"question": ["What is 1 + 22?", "What is 7?", "Sort 3, 1.", "What is 2?", "What is 9?"],
                          "answer": ["23", "7", "1, 3", "2", "9"], "module": ["m1", "m1", "m2", "m2", "m3"],
                          "gradable": [True] * 5})
    panel = Episodes.from_frame(V.Bytes(), frame)
    assert report_problems(panel) == [0, 2, 4]
    monkeypatch.setattr("postraining.latent_jepa.rl.BENCH_CHUNK", chunk)  # 2: the shown prompts straddle chunks
    decided = decide("latent", model, decoder, varied_std(model), env, panel, REPORT_SAMPLES, 0)
    # Every prompt keeps its complete outcomes; only the module representatives are rendered.
    assert all(len(r) == REPORT_SAMPLES for r in decided["sampled_rewards"])
    assert [t[0] is not None for t in decided["sampled_text"]] == [True, False, True, False, True]
    assert all(t is None for t in decided["text"])  # the report shows policy draws only
    attempts = bench_attempts(decided, panel)
    assert [a["dataset_index"] for a in attempts[::REPORT_SAMPLES]] == ["m1:0", "m2:2", "m3:4"]
    paths = write_benchmark_report(tmp_path, 0, {"accuracy": 0.0, "policy_accuracy": 0.0}, attempts,
                                   problem_count=3, samples_per_problem=REPORT_SAMPLES)
    page = paths["report"].read_text()
    assert page.count('class="projection"') == 3 * REPORT_SAMPLES
    assert all("<li>" not in s for s in stream_html(page))


@pytest.mark.parametrize("env_index", (0, 1))
def test_shared_prefix_policy_equals_the_full_forward_in_value_and_gradient(envs, env_index):
    env = envs[env_index]
    model, decoder = latent_model()
    std = varied_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=3)
    assert ro.shared_columns() > 1

    def full():
        z, key_valid, _ = sequence(ro.forced_latents(model), ro.prompt_valid, ro.latents, ro.valid)
        positions, mask = padded_layout(key_valid[:, :-1], model.cfg.max_len)
        mu, h = model.predict(z[:, :-1], positions=positions, mask=mask, track=False)
        return ro.action_outputs(mu).float(), std(ro.action_outputs(h)), ro.action_outputs(h)

    def gradients(run):
        model.zero_grad()
        std.zero_grad()
        mu, sigma, h = run()
        # Every row weighted differently, so a row's gradient cannot hide behind another's.
        weight = torch.arange(1, mu.shape[0] + 1, dtype=mu.dtype)[:, None, None]
        ((mu + sigma).square() * weight).sum().backward()
        return (mu.detach(), sigma.detach(), h.detach()), {
            n: p.grad.clone() for n, p in (*model.named_parameters(), *std.named_parameters()) if p.grad is not None}

    shared_out, shared_grad = gradients(lambda: latent_policy(model, std, ro, states=True))
    full_out, full_grad = gradients(full)
    for a, b in zip(shared_out, full_out):
        assert torch.allclose(a, b, atol=2e-5)
    assert set(shared_grad) == set(full_grad) and any(n.startswith("encoder") for n in full_grad)
    for name, g in full_grad.items():
        assert torch.allclose(shared_grad[name], g, rtol=1e-3, atol=1e-3 * float(g.abs().amax()) + 1e-6), name


def test_shared_thought_positions_keep_the_tail_and_answer_where_fewer_slots_put_them(tmp_path):
    c = corpus(fake_corpus(tmp_path / "c"), slots=0)
    few, many = TextEnv(c, max_answer=6, think=2), TextEnv(c, max_answer=6, think=9, think_positions=2)
    assert len(few.train) == len(many.train) and few.train.questions == many.train.questions
    assert many.contract()["think"] == {"slots": 9, "positions": 2} and few.contract()["think"] == {"slots": 2}
    model, decoder = latent_model()
    std = varied_std(model)
    ro = many.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    z, key_valid, _ = ro.sequence()
    positions = ro.layout(key_valid[:, :-1], model.cfg.max_len)[0]
    plain = few.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    plain_positions = plain.layout(plain.sequence()[1][:, :-1], model.cfg.max_len)[0]
    cols = think_columns(ro.prompt_latents.shape[1], 9)
    assert torch.equal(positions[:, cols.stop:], plain_positions[:, cols.start + 2:][:, :positions.shape[1] - cols.stop])
    assert torch.equal(positions[:, :cols.start], plain_positions[:, :cols.start])
    for row, start in zip(positions, plain_positions[:, cols.start]):
        assert row[cols].tolist() == [int(start) + s * 2 // 9 for s in range(9)]
    # The free run's own layout is the replay's, on static and dict caches alike.
    for env in (many, TextEnv(c, max_answer=6, think=9, think_positions=2, static_kv=True)):
        ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
        with torch.no_grad():
            mu = latent_policy(model, std, ro)[0]
        actions, means, _, valid = ro.actions()
        assert (mu - means)[valid].abs().amax() < 1e-4


def test_answer_credit_drops_exactly_the_thoughts_scores(envs):
    _, env = envs
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    ro.rewards = torch.tensor([1.0, 0, 1, 1, 0, 1])
    train_only(model, ACTOR_MODULES["latent"])
    old = tuple(y + 0.01 for y in latent_policy(model, std, ro))  # a nonzero ratio on every action
    valid = ro.actions()[3]
    answer = (torch.arange(valid.shape[1]) >= ro.think).expand_as(valid)

    def objective(region):
        return float(latent_terms(model, std, None, decoder, ro, old, None, "score", region)["objective"])

    assert objective(answer) + objective(~answer) == pytest.approx(objective(torch.ones_like(valid)), abs=1e-5)
    assert objective(~answer) != 0


def test_sft_after_thoughts_reads_the_replayed_layout_and_stops_at_thoughts(envs):
    _, env = envs
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    train_only(model, ACTOR_MODULES["latent"])
    old = latent_policy(model, std, ro)
    valid = ro.actions()[3]
    gold = env.gold_after_thoughts(PROMPTS, 2, valid.device)
    terms = latent_terms(model, std, None, decoder, ro, old, None, "sft", torch.ones_like(valid), gold)
    assert terms["objective"].requires_grad and terms["objective"] > 0
    grads = torch.autograd.grad(terms["objective"], list(model.mu_proj.parameters()))
    assert any(g.abs().sum() > 0 for g in grads)
    # Another row's thoughts change the loss: the answer really reads them.
    ro.prompt_latents = ro.prompt_latents.clone()
    cols = think_columns(ro.prompt_latents.shape[1], K)
    ro.prompt_latents[:, cols] = ro.prompt_latents[:, cols].roll(1, 0)
    other = latent_terms(model, std, None, decoder, ro, old, None, "sft", torch.ones_like(valid), gold)
    assert abs(float(terms["objective"]) - float(other["objective"])) > 1e-6


def test_sft_after_more_thoughts_than_gold_columns(tmp_path):
    env = TextEnv(corpus(fake_corpus(tmp_path / "w"), slots=0), max_answer=6, think=40, think_positions=2)
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    valid = ro.actions()[3]
    gold = env.gold_after_thoughts(PROMPTS, 2, valid.device)
    assert gold[0].shape[1] < 40
    terms = latent_terms(model, std, None, decoder, ro, old, None, "sft", torch.ones_like(valid), gold)
    assert terms["objective"] > 0 and terms["objective"].requires_grad
    assert not terms["kl"].requires_grad  # one graph per update: the policy pass is only read


def test_gold_after_thoughts_does_not_rebuild_the_pools(envs, monkeypatch):
    _, env = envs
    plain = envs[0].gold_sequences(PROMPTS, "cpu")
    monkeypatch.setattr(TextEnv, "_pool", lambda *a: (_ for _ in ()).throw(AssertionError("rebuilt per iteration")))
    for a, b in zip(env.gold_after_thoughts(PROMPTS, 1, "cpu"), plain):
        assert torch.equal(a, b)


def test_shared_thoughts_equal_each_rows_own_noise_free_thoughts():
    """Thoughts run once per prompt, then expand: the same thoughts and answers as every row running its own."""
    from postraining.latent_jepa.text import episode_rollout

    model, decoder = latent_model()
    model.eval()
    args = dict(slots=6, max_answer=6, think=True, think_positions=2, std=fixed_std(model), group=4, answer_noise=False)
    with torch.no_grad():
        own = episode_rollout(model, decoder, PROMPTS, thought_noise=False, generator=gen(1), **args)
        shared = episode_rollout(model, decoder, PROMPTS, thought_noise=False, shared_thoughts=True, generator=gen(1), **args)
    assert torch.allclose(own.prompt_latents, shared.prompt_latents, atol=1e-5)
    assert torch.allclose(own.think_means, shared.think_means, atol=1e-5)
    assert torch.equal(own.tokens, shared.tokens) and torch.equal(own.rewards, shared.rewards)
    assert not shared.think_noise.any()


def test_noise_free_env_shares_thoughts_and_records_it(tmp_path):
    from postraining.latent_jepa.env import TextEnv
    from postraining.latent_jepa.text import think_columns
    from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=6, think_positions=2, thought_noise=False)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=fixed_std(model), group=4, generator=gen(2))
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    assert torch.equal(ro.prompt_latents[0, cols], ro.prompt_latents[3, cols])
    assert env.contract()["think"]["noise"] == "off"
