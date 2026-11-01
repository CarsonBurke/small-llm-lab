"""Verified drafts: the layout, and each block's direct term."""

from __future__ import annotations

import torch

from postraining.latent_jepa.drafts import DraftLayout, draft_answers, draft_q
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.rl import latent_policy
from postraining.latent_jepa.text import think_columns
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

LAYOUT = DraftLayout(2, 3)


def rollout(tmp_path, noisy=True):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=LAYOUT.slots, think_positions=0,
                  own_thought_rows=True, draft_period=LAYOUT.period)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    std, lattice = fixed_std(model), env.answer_lattice(PROMPTS, 1, "cpu")
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std if noisy else None, horizon=lattice.horizon, generator=gen(0),
                         answer_noise=not noisy)
    return model, std, decoder, env, ro, lattice


def test_layout_counts_closers_and_latents():
    assert LAYOUT.slots == 10
    assert LAYOUT.latents(0) == slice(2, 5) and LAYOUT.latents(1) == slice(7, 10)
    assert LAYOUT.row_offsets().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]


def test_each_blocks_closers_are_the_answers_closers(tmp_path):
    _, _, _, _, ro, _ = rollout(tmp_path)
    width = ro.prompt_latents.shape[1]
    closers = ro.prompt_latents[:, width - 2:]
    thoughts = ro.prompt_latents[:, think_columns(width, ro.think)]
    for start in (0, LAYOUT.period):
        assert torch.equal(thoughts[:, start:start + 2], closers)
    assert not torch.equal(thoughts[:, 2], thoughts[:, 3])


def test_noise_free_answers_feed_their_means_while_thoughts_keep_noise(tmp_path):
    _, _, _, _, ro, _ = rollout(tmp_path)
    assert torch.equal(ro.latents * ro.valid[..., None], ro.means * ro.valid[..., None])
    assert ro.think_noise[:, LAYOUT.latents(0)].abs().sum() > 0


def test_a_blocks_term_reaches_only_its_own_means(tmp_path):
    model, std, decoder, _, ro, lattice = rollout(tmp_path)
    mu, sigma = latent_policy(model, std, ro)
    leaf = mu.detach().requires_grad_(True)
    q = draft_q(leaf, sigma.detach(), ro, decoder, lattice, LAYOUT, 1)
    q.sum().backward()
    per_slot = leaf.grad.abs().sum((0, 2))
    assert per_slot[LAYOUT.latents(0)].sum() == 0 and per_slot[ro.think:].sum() == 0
    assert per_slot[:LAYOUT.period + 2].sum() == 0
    thoughts = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)][:, LAYOUT.latents(1)]
    valid = torch.arange(LAYOUT.width)[None] < lattice.horizon[:, None]
    assert torch.allclose(q.detach(), expected_exact_match(decoder(thoughts).log_softmax(-1), valid, lattice), atol=1e-4)


def test_a_replay_that_is_not_the_rollout_fails_closed(tmp_path):
    model, std, decoder, _, ro, lattice = rollout(tmp_path)
    mu, sigma = latent_policy(model, std, ro)
    try:
        draft_q(mu.detach() + 1, sigma.detach(), ro, decoder, lattice, LAYOUT, 0)
    except ValueError:
        return
    raise AssertionError("a moved replay passed")


def test_draft_answers_hold_one_answer_per_row_and_block(tmp_path):
    _, _, decoder, env, ro, _ = rollout(tmp_path, noisy=False)
    drafted = draft_answers(ro, decoder, env.vocab, LAYOUT)
    assert len(drafted) == ro.valid.shape[0] and all(len(row) == LAYOUT.blocks for row in drafted)


def test_draft_rows_copy_the_text_rows_and_only_later_blocks_differ():
    model, _ = latent_model()
    before = model.predictor.pos.data.clone()
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    added = model.predictor.pos.data[before.shape[0]:]
    assert torch.equal(added[:LAYOUT.period], before[1:1 + LAYOUT.period])
    assert not torch.equal(added[LAYOUT.period:], before[1:1 + LAYOUT.period])
