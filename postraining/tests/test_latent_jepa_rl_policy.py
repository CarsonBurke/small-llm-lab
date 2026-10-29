"""The aligned RL contract: the state-dependent single-draw Gaussian policy,
the score estimator's std gradient, and main-format telemetry and reports."""

from __future__ import annotations

import json
import time

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from postraining.latent_jepa import policy as P
from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.rl import (ACTOR_MODULES, bench_attempts, bench_metrics, purge_bench_after, group_advantage, latent_policy,
                                        latent_terms, majority_correct, rollout_capture, rollout_tags, thought_tags,
                                        trajectory_mean)
from postraining.latent_jepa.env import Rollout
from postraining.latent_jepa.runs import Run
from postraining.latent_jepa.telemetry import resolve
from postraining.latent_jepa.text import EpisodeRollout
from postraining.tests.test_latent_jepa_rl import PROMPTS, env, gen, latent_model, train_only  # noqa: F401


@pytest.mark.parametrize("initial", [0.1, 0.2])
def test_std_head_starts_state_independent_at_the_initial_std_without_touching_the_global_rng(initial):
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    head = P.ThoughtStd(32, 16, initial)
    assert torch.equal(torch.rand(3), expected)
    sigma = head(torch.randn(5, 7, 32, generator=gen(1)) * 10)
    # Every coordinate starts at the std as given, whatever the latent width.
    torch.testing.assert_close(sigma, torch.full_like(sigma, initial), rtol=1e-6, atol=0)
    assert head.contract() == {"schema": P.POLICY_SCHEMA, "initial_std": initial}
    with torch.no_grad():
        head.head.weight.normal_(generator=gen(2))
    varied = head(torch.randn(5, 7, 32, generator=gen(3)))
    assert float(varied.std()) > 0 and bool((varied > 0).all())
    # unit_rms(h): the std depends on the state's direction, not its scale.
    h = torch.randn(4, 32, generator=gen(4))
    torch.testing.assert_close(head(h), head(3.0 * h))


def test_log_prob_and_kl_are_the_diagonal_gaussians():
    mu, mu2 = torch.randn(6, 5, generator=gen(5)), torch.randn(6, 5, generator=gen(6))
    std, std2 = torch.rand(6, 5, generator=gen(7)) + 0.1, torch.rand(6, 5, generator=gen(8)) + 0.1
    z = torch.randn(6, 5, generator=gen(9))
    p, q = torch.distributions.Normal(mu, std), torch.distributions.Normal(mu2, std2)
    torch.testing.assert_close(P.log_prob(z, mu, std), p.log_prob(z).sum(-1))
    mean, scale = P.kl(mu, std, mu2, std2)
    torch.testing.assert_close(mean + scale, torch.distributions.kl_divergence(p, q).sum(-1))
    torch.testing.assert_close(P.kl(mu, std, mu2, std)[1], torch.zeros(6), atol=1e-6, rtol=0)
    torch.testing.assert_close(P.kl(mu, std, mu, std2)[0], torch.zeros(6))


def test_score_trains_the_std_head_by_the_return_times_eps_squared_minus_one(env):
    """At the first epoch, d objective / d b_j for the std head's bias is
    -mean_rows sum_slots A (eps_j^2 - 1) * sigmoid(b_j) / sigma_j: the
    score of log sigma, with no entropy term."""
    model, decoder = latent_model()
    k = model.cfg.latent_dim
    std = P.ThoughtStd(model.cfg.dim, k, 0.5)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(10), group=2)
    ro.rewards = torch.tensor([1.0, 0, 1, 1, 0, 1])
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    terms = latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.valid))
    grad = torch.autograd.grad(terms["objective"], std.head.bias)[0]
    adv = group_advantage(ro.rewards, 2)[:, None, None]
    sigma = old[1]
    per = -adv * (ro.noise.square() - 1) * torch.sigmoid(std.head.bias) / sigma
    want = (per * ro.valid[..., None]).sum(1).mean(0)
    torch.testing.assert_close(grad, want, rtol=1e-4, atol=1e-6)
    assert float(terms["kl"].detach()) < 1e-12 and float(terms["kl_scale"]) < 1e-12


def test_score_with_a_fresh_std_head_is_the_fixed_scale_score(env):
    """The previous contract's estimator is the special case of a
    state-independent std: same objective, same mean gradient."""
    model, decoder = latent_model()
    k = model.cfg.latent_dim
    std = P.ThoughtStd(model.cfg.dim, k, 0.5).requires_grad_(False)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(11), group=2)
    fixed = env.rollout(model, decoder, PROMPTS, noise_scale=0.5, generator=gen(11), group=2)
    torch.testing.assert_close(ro.latents, fixed.latents, atol=1e-6, rtol=1e-6)
    ro.rewards = torch.tensor([1.0, 0, 0, 1, 1, 1])
    train_only(model, ACTOR_MODULES["latent"])
    with torch.no_grad():
        old = latent_policy(model, std, ro)
    objective = latent_terms(model, std, None, decoder, ro, old, None, "score", torch.ones_like(ro.valid))["objective"]
    mu = latent_policy(model, std, ro)[0]
    log_ratio = -0.5 * ((ro.latents - mu) / 0.5).square().sum(-1) + 0.5 * ((ro.latents - old[0]) / 0.5).square().sum(-1)
    reference = trajectory_mean(-group_advantage(ro.rewards, 2)[:, None] * log_ratio.exp(), ro.valid)
    params = list(model.mu_proj.parameters())
    for g, r in zip(torch.autograd.grad(objective, params), torch.autograd.grad(reference, params)):
        torch.testing.assert_close(g, r, atol=1e-6, rtol=1e-4)


def fake_rollout(rewards, lengths, group, end=V.END_ANSWER, pad=V.PAD):
    rows, width = len(rewards), max(lengths)
    tokens = torch.full((rows, width), pad)
    valid = torch.zeros(rows, width, dtype=torch.bool)
    answers = []
    for i, n in enumerate(lengths):
        valid[i, :n] = True
        tokens[i, :n] = ord("5")
        tokens[i, n - 1] = end if rewards[i] else 5
        answers.append("x" if rewards[i] else None)
    empty = torch.zeros(rows, 0)
    return EpisodeRollout([], empty, empty, empty, empty, empty, empty, tokens, valid, answers,
                          torch.tensor(rewards, dtype=torch.float32), group)


class FakePrompts:
    vocab = V.Bytes()

    def __init__(self, modules):
        self.modules = modules
        self.questions = [f"q{i}" for i in range(len(modules))]
        self.answers = ["x"] * len(modules)

    def __len__(self):
        return len(self.modules)


def test_rollout_tags_are_mains_pool_metrics_overall_and_per_source():
    ro = fake_rollout([1, 0, 1, 1, 0, 0], [2, 3, 2, 2, 4, 1], group=2)
    prompts = FakePrompts(["a", "b", "a"])
    tags = resolve(rollout_tags(ro, prompts, end_answer=V.END_ANSWER))
    assert tags["reward/mean"] == pytest.approx(0.5) == tags["reward/exact_accuracy"]
    assert tags["reward/within_group_std"] == pytest.approx((0.5 + 0 + 0) / 3)  # population std per group
    assert tags["reward/mixed_group_fraction"] == pytest.approx(1 / 3)
    assert tags["reward/ended_fraction"] == pytest.approx(0.5)
    assert tags["behavior/actions_per_trajectory"] == pytest.approx(14 / 6)
    assert tags["source/a/reward_mean"] == pytest.approx(0.25) and tags["source/b/reward_mean"] == pytest.approx(1.0)
    assert tags["source/a/mixed_group_fraction"] == pytest.approx(0.5)
    assert {k.split("/")[0] for k in tags} == {"reward", "behavior", "source"}


def test_thought_tags_see_state_dependence():
    tokens = fake_rollout([1, 0], [2, 2], group=2)
    mu = torch.zeros(2, 2, 4)
    flat = torch.full((2, 2, 4), 0.1)
    ro = Rollout(None, torch.zeros(2, 3, 4), torch.ones(2, 3, dtype=torch.bool), mu + flat, mu, torch.ones_like(mu),
                 tokens.tokens, tokens.valid, tokens.rewards, tokens.answers, 2, tokens.valid.clone())
    tags = resolve(thought_tags(ro, mu, flat))
    assert tags["behavior/thought_component_std"] == pytest.approx(0.1)
    assert tags["behavior/thought_sigma_vector"] == pytest.approx(0.2)
    assert tags["behavior/sampled_noise_norm"] == pytest.approx(0.2)
    assert tags["behavior/thought_log_std_state_spread"] == pytest.approx(0.0, abs=1e-6)
    varied = flat.clone()
    varied[0] *= 2
    assert resolve(thought_tags(ro, mu, varied))["behavior/thought_log_std_state_spread"] > 0.3


def test_majority_uses_mains_random_tie_break_in_expectation():
    assert majority_correct(["1", "1", "2"], "1") == 1.0
    assert majority_correct(["1", "2"], "1") == 0.5
    assert majority_correct(["2", "2", "1"], "1") == 0.0
    assert majority_correct([None, None, "1"], "1") == 1.0
    assert majority_correct([None, None], "1") == 0.0


def decided_fixture():
    return {"answer": ["1", None], "reward": [1.0, 0.0], "length": [2, 5], "ended": [True, False],
            "sampled_answers": [["1", "2", "1", "1"], ["3", "3", None, "4"]],
            "sampled_rewards": [[1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            "sampled_lengths": [[2, 2, 2, 2], [3, 3, 9, 3]],
            "sampled_ended": [[True] * 4, [True, True, False, True]],
            "sampled_text": [[{"emitted_text": "a", "emitted_segments": [], "emitted_token_count": 2}] * 4,
                             [{"emitted_text": "b", "emitted_segments": [], "emitted_token_count": 3}] * 4]}


def test_bench_metrics_and_mains_report_grid(tmp_path):
    from postraining.benchmark_report import write_benchmark_report

    decided = decided_fixture()
    for key in decided:  # four prompts, two per module
        decided[key] = decided[key] * 2
    metrics = bench_metrics(decided, ["1", "4", "1", "4"])
    assert metrics["accuracy"] == pytest.approx(4 / 8) and metrics["deterministic_accuracy"] == pytest.approx(0.5)
    assert metrics["pass_at_samples"] == 1.0 and metrics["majority_accuracy"] == pytest.approx(0.5)
    assert metrics["prompt_mixed_reward_fraction"] == 1.0
    prompts = FakePrompts(["a", "a", "b", "b"])
    attempts = bench_attempts(decided, prompts)
    # One problem per module (each module's first panel prompt), not the panel's head.
    assert sorted({a["dataset_index"] for a in attempts}) == ["a:0", "b:2"]
    assert [a["problem_index"] for a in attempts] == [0] * 4 + [1] * 4
    paths = write_benchmark_report(tmp_path, 250, metrics, attempts, reward_schema="exact_string_match",
                                   problem_count=2, samples_per_problem=4)
    page = paths["report"].read_text()
    assert "step 250" in page and "Ground truth" in page
    assert json.loads(paths["latest"].read_text())["metrics"]["majority_accuracy"] == pytest.approx(0.5)


def test_rollout_capture_renders_through_mains_report(tmp_path):
    from postraining.rollout_report import load_json_captures, write_rollout_samples

    ro = fake_rollout([1, 0, 0, 0, 1, 1], [2, 3, 2, 2, 4, 1], group=2)
    prompts = FakePrompts(["a", "b", "a"])
    payload = rollout_capture(25, 26, ro, prompts)
    labels = {(s["source"], s["label"]) for s in payload["samples"]}
    assert labels == {("a", "correct"), ("a", "incorrect"), ("b", "incorrect")}
    assert payload["groups_offered"] == {"a": 2, "b": 1}
    page = write_rollout_samples(tmp_path, payload)
    assert page.exists() and load_json_captures(tmp_path)[0]["metrics_step"] == 26


def test_run_scalars_use_mains_raw_tags(tmp_path):
    run = Run(tmp_path / "run", {"stage": "test"})
    run.scalars(3, {"reward/mean": 0.25, "bench/accuracy": 0.5}, "train")
    run.close()
    events = EventAccumulator(str(run.tensorboard)).Reload()
    assert set(events.Tags()["scalars"]) == {"reward/mean", "bench/accuracy"}
    assert events.Scalars("reward/mean")[0].step == 3
    row = json.loads((run.dir / "metrics.jsonl").read_text().splitlines()[0])
    assert row == {"step": 3, "kind": "train", "reward/mean": 0.25, "bench/accuracy": 0.5}


def test_resume_purges_the_telemetry_after_the_checkpoint_like_main(tmp_path):
    from postraining.benchmark_report import write_benchmark_report

    run = Run(tmp_path / "run", {"stage": "test"})
    for step in (1, 2, 3):
        run.scalars(step, {"reward/mean": step / 10}, "train")
    run.close()
    # TensorBoard orders event files by name, whose first field is the creation
    # second: a resume is a later process, so its file sorts after the first's.
    time.sleep(1.1)
    run = Run(tmp_path / "run", {"stage": "test"})  # resumed from a checkpoint at step 2
    assert run.purge_after(2) == 1
    run.scalars(3, {"reward/mean": 0.9}, "train")
    run.close()
    events = EventAccumulator(str(run.tensorboard)).Reload()
    assert [(e.step, round(e.value, 4)) for e in events.Scalars("reward/mean")] == [(1, 0.1), (2, 0.2), (3, 0.9)]
    assert [json.loads(r)["step"] for r in (run.dir / "metrics.jsonl").read_text().splitlines()] == [1, 2, 3]

    decided = decided_fixture()
    for key in decided:
        decided[key] = decided[key] * 2
    attempts = bench_attempts(decided, FakePrompts(["a", "b", "c", "d"]))
    for step in (250, 500):
        write_benchmark_report(run.dir, step, bench_metrics(decided, ["1", "4", "1", "4"]), attempts,
                               reward_schema="exact_string_match", problem_count=4, samples_per_problem=4)
        (run.dir / f"outcomes_dev_iter{step}.jsonl").write_text("{}\n")
    assert purge_bench_after(run.dir, 250) == 2
    assert not (run.dir / "outcomes_dev_iter500.jsonl").exists() and (run.dir / "outcomes_dev_iter250.jsonl").exists()
    assert json.loads((run.dir / "bench_answers" / "latest.json").read_text())["step"] == 250
    assert "step 250" in (run.dir / "bench_answers.html").read_text()
