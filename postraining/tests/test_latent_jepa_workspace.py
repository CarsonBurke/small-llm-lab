"""A fixed workspace: every query reads the prompt and the last W thoughts, and replay agrees."""

from __future__ import annotations

import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.model import workspace_keep, workspace_positions
from postraining.latent_jepa.rl import latent_policy
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def test_keep_reads_the_prompt_and_the_last_window():
    keep = workspace_keep(9, slice(2, 7), 2, "cpu")
    assert keep[3, 2:7].tolist() == [True, True, False, False, False]
    assert keep[6, 2:7].tolist() == [False, False, False, True, True]
    assert keep[8, 2:7].tolist() == [False, False, False, True, True]
    assert keep[:, :2].all()


def test_ring_positions_put_the_tail_where_the_window_sized_run_has_it():
    positions = workspace_positions(torch.arange(9)[None], slice(2, 7), 2)[0].tolist()
    assert positions == [0, 1, 2, 3, 2, 3, 2, 4, 5]


def env_at(tmp_path, k, w=None):
    return TextEnv(corpus(fake_corpus(tmp_path / f"c{k}{w}"), slots=0), max_answer=6, think=k, think_window=w)


def test_a_window_of_all_the_thoughts_is_the_plain_run(tmp_path):
    model, decoder = latent_model()
    std = fixed_std(model)
    a = env_at(tmp_path, 5).rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    b = env_at(tmp_path, 5, 5).rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    assert torch.allclose(a.means, b.means, atol=1e-5) and torch.allclose(a.think_means, b.think_means, atol=1e-5)


def test_replay_reproduces_a_narrow_workspace(tmp_path):
    model, decoder = latent_model()
    std = fixed_std(model)
    ro = env_at(tmp_path, 7, 2).rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    actions, means, _, valid = ro.actions()
    with torch.no_grad():
        mu, _ = latent_policy(model, std, ro)
    assert torch.allclose(mu[valid], means[valid], atol=1e-4)


def test_the_window_changes_the_run(tmp_path):
    model, decoder = latent_model()
    std = fixed_std(model)
    a = env_at(tmp_path, 7, 2).rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    b = env_at(tmp_path, 7, 7).rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    assert not torch.allclose(a.means[:, 0], b.means[:, 0], atol=1e-4)
