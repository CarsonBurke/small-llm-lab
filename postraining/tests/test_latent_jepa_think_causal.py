"""The causal probe's hooks reach the bounds they should."""

from __future__ import annotations

import torch

from postraining.latent_jepa.text import episode_rollout, think_columns
from postraining.latent_jepa.think_causal_probe import Intervene
from postraining.tests.test_latent_jepa_rl import PROMPTS, latent_model


K = 5


def run(model, decoder, prompts, cell=None, **kw):
    width = max(len(prompts.prompt(i, K)) for i in range(len(prompts)))
    hooks = None if cell is None else Intervene(model, think_columns(width, K), cell)
    try:
        return episode_rollout(model, decoder, prompts, slots=K, max_answer=6, think=True, **kw)
    finally:
        if hooks:
            hooks.close()


def test_hide_all_by_hook_is_the_rollouts_own_hiding():
    model, decoder = latent_model()
    a = run(model, decoder, PROMPTS, {"hide": "all"})
    b = run(model, decoder, PROMPTS, hide_thoughts=torch.ones(K, dtype=torch.bool))
    assert torch.allclose(a.means, b.means, atol=1e-5)


def test_every_layer_hidden_one_by_one_composes_to_hide_all():
    model, decoder = latent_model()
    a = run(model, decoder, PROMPTS, {"hide": "all", "layers": tuple(range(len(model.predictor.blocks)))})
    b = run(model, decoder, PROMPTS, {"hide": "all"})
    assert torch.equal(a.means, b.means)


def test_interventions_do_not_touch_the_thought_stream():
    model, decoder = latent_model()
    base = run(model, decoder, PROMPTS)
    for cell in ({"hide": "all"}, {"v": "zero"}, {"k": "roll"}, {"hide": "answers"}, {"hide": "closers"}):
        other = run(model, decoder, PROMPTS, cell)
        assert torch.equal(base.think_means, other.think_means)


def test_hiding_from_answers_keeps_the_closers_first_answer_state():
    model, decoder = latent_model()
    base, answers = run(model, decoder, PROMPTS), run(model, decoder, PROMPTS, {"hide": "answers"})
    assert torch.equal(base.means[:, 0], answers.means[:, 0])  # the first answer mean comes from the closers
    assert not torch.allclose(base.means[:, 1], answers.means[:, 1], atol=1e-6)


def test_one_head_changes_less_than_all_of_them():
    model, decoder = latent_model()
    base = run(model, decoder, PROMPTS)
    one = run(model, decoder, PROMPTS, {"hide": "all", "layers": (0,), "heads": (0,)})
    every = run(model, decoder, PROMPTS, {"hide": "all"})
    d = lambda x: float((x.means[:, 0] - base.means[:, 0]).norm())
    assert 0 < d(one) < d(every)
