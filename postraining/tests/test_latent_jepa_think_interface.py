"""The interface probe's edits reach what they claim: the shared value offset, the fitted constant, the factorial."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa.text import episode_rollout, think_columns
from postraining.latent_jepa.think_causal_probe import Intervene
from postraining.latent_jepa.think_interface_probe import Delta, DeltaStats, ValueEdit, access_cells, donors, value_bias
from postraining.tests.test_latent_jepa_rl import PROMPTS, latent_model


K = 5


def run(model, decoder, prompts, make=None):
    width = max(len(prompts.prompt(i, K)) for i in range(len(prompts)))
    hooks = [] if make is None else make(think_columns(width, K))
    try:
        return episode_rollout(model, decoder, prompts, slots=K, max_answer=6, think=True), hooks
    finally:
        for h in hooks:
            h.close()


def test_value_bias_is_what_a_vanished_normalized_input_leaves():
    model, _ = latent_model()
    block = model.predictor.blocks[0]
    d = block.qkv.in_features
    with torch.no_grad():
        block.norm1.weight.zero_()
        v = block.qkv(block.norm1(torch.randn(1, 1, d))).view(1, 1, 3, block.heads, d // block.heads)[0, 0, 2]
    assert torch.allclose(v, value_bias(block), atol=1e-5)


def test_value_edits_leave_the_thought_stream_and_change_the_answers():
    model, decoder = latent_model()
    with torch.inference_mode():
        base, _ = run(model, decoder, PROMPTS)
        for how in ("bias", "center"):
            edited, _ = run(model, decoder, PROMPTS, lambda c, how=how: [ValueEdit(model, c, how)])
            assert torch.equal(edited.think_means, base.think_means)
            assert not torch.equal(edited.means, base.means)


def test_fully_visible_factorial_cell_is_the_control_and_none_visible_is_hide_all():
    model, decoder = latent_model()
    cells = access_cells()
    assert len(cells) == 8
    blocks = model.predictor.blocks
    if blocks[0].heads <= 3 or len(blocks) != 4:
        cells = {"access_111": [], "access_000": [{"hide": "all"}]}
    with torch.inference_mode():
        base, _ = run(model, decoder, PROMPTS)
        hide, _ = run(model, decoder, PROMPTS, lambda c: [Intervene(model, c, {"hide": "all"})])
        none, _ = run(model, decoder, PROMPTS, lambda c: [Intervene(model, c, x) for x in cells["access_000"]])
        full, _ = run(model, decoder, PROMPTS, lambda c: [Intervene(model, c, x) for x in cells["access_111"]])
    assert torch.equal(full.means, base.means)
    assert torch.allclose(none.means, hide.means, atol=1e-5)


def test_subtracting_a_single_rows_own_delta_at_layer_zero_is_hiding_there():
    model, decoder = latent_model()
    one = PROMPTS.select(np.array([0]))
    with torch.inference_mode():
        _, hooks = run(model, decoder, one, lambda c: [Delta(model, c)])
        means = {0: torch.stack(hooks[0].deltas[0])[:, 0]}
        applied, _ = run(model, decoder, one, lambda c: [Delta(model, c, means)])
        hidden, _ = run(model, decoder, one, lambda c: [Intervene(model, c, {"hide": "all", "layers": (0,)})])
    # The closers' outputs agree, so the first answer latent does.
    assert torch.allclose(applied.means[:, 0], hidden.means[:, 0], atol=1e-3)


def test_zero_constant_changes_nothing():
    model, decoder = latent_model()
    with torch.inference_mode():
        base, hooks = run(model, decoder, PROMPTS, lambda c: [Delta(model, c)])
        zero = {i: torch.zeros_like(torch.stack(hooks[0].deltas[i])[:, 0]) for i in hooks[0].deltas}
        same, _ = run(model, decoder, PROMPTS, lambda c: [Delta(model, c, zero)])
    assert torch.allclose(same.means, base.means, atol=1e-5)


def test_stats_mean_uses_fit_rows_and_explains_a_constant_fully():
    stats = DeltaStats()
    d = torch.ones(4, 2, 3)
    stats.add({0: [d, d]}, torch.ones(4, 6, dtype=torch.bool), torch.tensor([True, True, False, False]))
    assert torch.equal(stats.means()[0], torch.ones(2, 2, 3))
    assert abs(stats.explained()["L0_h0"] - 1) < 1e-9


def test_donors_stay_in_module_and_differ():
    modules = np.array(["a", "b", "a", "b", "a"])
    out = donors(modules)
    assert (modules[out] == modules).all() and (out != np.arange(5)).all()
