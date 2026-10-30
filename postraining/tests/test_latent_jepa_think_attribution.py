"""The attribution probe's bounds: hidden thoughts leave exactly the run they should."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.text import episode_rollout
from postraining.latent_jepa.think_credit_split import split_objectives
from postraining.tests.test_latent_jepa_rl import gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def setup(tmp_path):
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6)
    model, decoder = latent_model()
    return env, model, decoder, env.train.select(np.arange(4))


def run(env, model, decoder, prompts, k, p, hide=None):
    return episode_rollout(model, decoder, prompts, slots=k, max_answer=6, think=k > 0, think_positions=p if k else None,
                           hide_thoughts=None if hide is None else torch.full((k,), hide))


def test_every_thought_hidden_at_native_positions_is_the_zero_slot_run(tmp_path):
    env, model, decoder, prompts = setup(tmp_path)
    plain = run(env, model, decoder, prompts, 0, 0)
    hidden = run(env, model, decoder, prompts, 5, 0, hide=True)
    width = min(plain.means.shape[1], hidden.means.shape[1])
    assert torch.allclose(plain.means[:, :width], hidden.means[:, :width], atol=1e-5)
    assert plain.answers == hidden.answers


def test_hidden_thoughts_make_the_count_irrelevant_at_shared_positions(tmp_path):
    env, model, decoder, prompts = setup(tmp_path)
    a, b = (run(env, model, decoder, prompts, k, 2, hide=True) for k in (2, 7))
    assert torch.allclose(a.means[:, 0], b.means[:, 0], atol=1e-5)


def test_visible_thoughts_change_the_answer_state(tmp_path):
    env, model, decoder, prompts = setup(tmp_path)
    a, b = run(env, model, decoder, prompts, 5, 0), run(env, model, decoder, prompts, 5, 0, hide=True)
    assert not torch.allclose(a.means[:, 0], b.means[:, 0], atol=1e-5)


def test_the_split_objectives_sum_to_the_trained_one():
    logprob, coefficient = torch.randn(6, 9), torch.randn(6)
    answer, thought = split_objectives(logprob, coefficient, 4, 6)
    assert torch.isclose(answer + thought, (coefficient[:, None] * logprob).sum() / 6)
