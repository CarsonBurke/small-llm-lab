"""Source-level correctness of the token arm's score estimator and of the
step-response diagnostic's exact expected reward (byte vocabulary, where the
gold completion is the only one that decodes to the gold string)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.model import TokenLM
from postraining.latent_jepa.rl import ACTOR_MODULES, token_logits, token_terms
from postraining.latent_jepa.token_step_response import Params, estimator_check, gold_logp, gold_rollout, parse_args
from postraining.tests.test_latent_jepa_text import corpus, episodes, fake_corpus

QUESTIONS = ["What is 1 + 6?", "What is 2 + 21?"]
ANSWERS = ["7", "23"]


@pytest.fixture
def env(tmp_path):
    return TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6)


def lm(seed=0):
    torch.manual_seed(seed)
    return TokenLM(V.VOCAB, 32, 2, 2, 64).eval()


def trained(env, seed=1):
    """A small LM fit briefly to the gold answers (all of it: a random frozen
    tied head bounds the logits), so that J is estimable and samples end in
    ``</answer>``. The returned parameters are the token arm's actor (body)."""
    model = lm(seed)
    gold = gold_rollout(env, episodes(QUESTIONS, ANSWERS), "cpu")
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    while float(gold_logp(model, gold, [1.0])[0].detach().exp().min()) < 0.3:
        opt.zero_grad()
        (-gold_logp(model, gold, [1.0])[0].mean()).backward()
        opt.step()
    model.requires_grad_(False)
    params = [p for name in ACTOR_MODULES["token"] for p in getattr(model, name).parameters()]
    for p in params:
        p.requires_grad_(True)
    return model, Params(params)


def test_gold_logp_is_the_rollouts_own_log_probability(env):
    """A sampled answer, scored as if it were gold, has exactly the log-probability
    the rollout's replay assigns its tokens: the expected reward and the
    estimator see one policy."""
    model, _ = trained(env)
    prompts = episodes(QUESTIONS, ANSWERS)
    ro = env.token_rollout(model, prompts, temperature=2.0, generator=torch.Generator().manual_seed(3), group=64)
    rows = [i for i, a in enumerate(ro.answers) if a is not None]
    assert len({ro.answers[i] for i in rows}) > 2, "too few distinct parsable samples to check"
    for t in (0.5, 1.0):
        replay = token_logits(model, ro, t).log_softmax(-1).gather(-1, ro.tokens[..., None])[..., 0]
        replay = (replay * ro.valid).sum(-1)
        sampled = episodes([QUESTIONS[i // 64] for i in rows], [ro.answers[i] for i in rows])
        gold = gold_rollout(env, sampled, "cpu")
        torch.testing.assert_close(gold_logp(model, gold, [t])[0], replay[rows], rtol=1e-5, atol=1e-5)


def test_gold_rollout_holds_the_answer_then_end_answer(env):
    prompts = episodes(QUESTIONS, ANSWERS)
    gold = gold_rollout(env, prompts, "cpu")
    for i in range(len(prompts)):
        assert gold.tokens[i][gold.valid[i]].tolist() == [*prompts.answer_ids[i].tolist(), V.END_ANSWER]
        assert gold.prompt_tokens[i][gold.prompt_valid[i]].tolist() == prompts.prompt(i, 0)


def test_score_estimator_expectation_is_the_exact_gradient(env):
    """Monte Carlo: the mean group-mean score gradient is -((G-1)/G) grad J."""
    model, flat = trained(env)
    prompts = episodes(QUESTIONS, ANSWERS)
    gold = gold_rollout(env, prompts, "cpu")
    j = gold_logp(model, gold, [1.0])[0].exp()
    assert 0.3 <= float(j.min()) and float(j.max()) < 0.95
    group, batches = 32, 60
    exact = flat.grad(gold_logp(model, gold, [1.0])[0].exp().mean())
    gen = torch.Generator().manual_seed(5)
    score = []
    for _ in range(batches):
        with torch.no_grad():
            ro = env.token_rollout(model, prompts, temperature=1.0, generator=gen, group=group)
            old = token_logits(model, ro, 1.0).log_softmax(-1)
        score.append(flat.grad(token_terms(model, ro, old, 1.0, "score")["objective"]))
    score = torch.stack(score)
    check = estimator_check(score, exact.expand_as(score), group, reps=1000, generator=torch.Generator().manual_seed(0))
    lo, hi = check["projection_ratio_ci95"]
    assert lo < 1 < hi and lo > 0
    assert check["cos_mean"] > 0.8
    assert abs(check["cos_mean"] - check["cos_predicted"]) < 0.1


def test_estimator_check_on_a_known_estimator():
    torch.manual_seed(0)
    k, n, group = 400, 500, 8
    exact = torch.zeros(k, n)
    exact[:, 0] = 1.0
    c = (group - 1) / group
    score = -c * exact + 0.5 * torch.randn(k, n)
    check = estimator_check(score, exact, group, generator=torch.Generator().manual_seed(1))
    assert check["snr_exact"] == pytest.approx(c * c / (n * 0.25), rel=0.1)
    lo, hi = check["projection_ratio_ci95"]
    assert lo < 1 < hi
    assert check["cos_mean"] == pytest.approx(check["cos_predicted"], abs=0.05)
    biased = estimator_check(-score, exact, group, generator=torch.Generator().manual_seed(1))
    assert biased["projection_ratio_ci95"][1] < 0


def test_params_round_trip():
    model = lm()
    params = list(model.body.parameters())
    flat = Params(params)
    shifted = flat.origin + 1.0
    flat.set(shifted)
    assert torch.equal(flat.get(), shifted)
    flat.set(flat.origin)
    assert torch.equal(flat.get(), flat.origin)


def test_the_pools_must_fit_the_batches():
    base = ["--run-dir", "r", "--pretrain", "p"]
    assert parse_args(base).batches == 64
    with pytest.raises(SystemExit):
        parse_args(base + ["--batches", "16"])
    with pytest.raises(SystemExit):
        parse_args(base + ["--temperatures", "0"])
