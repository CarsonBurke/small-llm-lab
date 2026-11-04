"""TL0's replay, its law maps and its unbiased dot."""

from __future__ import annotations

import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.text import think_columns
from postraining.latent_jepa.tl0_probe import cross_dot, thought_map, weighted_value, winner_similarity
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def think_env(tmp_path):
    return TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=6, think_positions=2)


def test_replay_by_recorded_noise_and_by_recorded_thoughts_agree(tmp_path):
    model, decoder = latent_model()
    model.eval()
    env, std = think_env(tmp_path), fixed_std(model)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std, group=4, generator=gen(0))
        cols = think_columns(ro.prompt_latents.shape[1], 6)
        by_noise = env.rollout(model, decoder, PROMPTS, std=std, group=4, generator=gen(1), noise_map=thought_map(y=ro.think_noise))
        by_thought = env.rollout(model, decoder, PROMPTS, std=std, group=4, generator=gen(2), think_forced=ro.prompt_latents[:, cols],
                                 think_override=torch.ones(6, dtype=torch.bool))
    assert torch.allclose(by_noise.prompt_latents[:, cols], ro.prompt_latents[:, cols], atol=1e-5)
    assert torch.allclose(by_thought.prompt_latents[:, cols], ro.prompt_latents[:, cols], atol=1e-5)


def test_a_block_shift_moves_only_its_slots():
    delta = torch.ones(1, 3, 2)
    noise = thought_map(delta=delta, group=2, lam=2.0, slots={1})
    mu, scale, eps = torch.zeros(2, 2), torch.ones(2, 2), torch.zeros(2, 2)
    assert noise("thought", mu, scale, eps).sum() == 0
    assert (noise("thought", mu, scale, eps) == 2).all()
    assert noise("answer", mu, scale, eps).sum() == 0


def test_weighted_value_and_similarity():
    q = torch.tensor([[0.0, 1.0], [0.5, 0.5]]).double()
    w = torch.tensor([[0.0, 2.0], [0.0, 0.0]]).double()
    assert weighted_value(q, w).tolist() == [1.0, 0.5]
    y = torch.randn(2, 128, 3, 2)
    y[:, :] = y[:, :1]
    top, rand = winner_similarity(y, torch.rand(2, 128), gen(0))
    assert (top > .99).all() and (rand > .99).all()


def test_cross_dot_is_unbiased_where_a_plain_dot_of_noise_is_not():
    torch.manual_seed(0)
    mean = torch.zeros(4000)
    mean[0] = 1.0
    a, b = mean + torch.randn(16, 4000), -mean + torch.randn(16, 4000)
    dot, se = cross_dot(a, b)
    assert abs(dot + 1) < 3 * se + .5 and se > 0
    self_dot, _ = cross_dot(a, a)
    assert abs(self_dot - 1) < 40  # the diagonal's 4000 would be there without the U-statistic
