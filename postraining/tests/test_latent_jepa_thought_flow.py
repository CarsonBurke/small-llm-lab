"""FM2's head, path and thought map (no neural execution on the GPU)."""

from __future__ import annotations

import torch

from postraining.latent_jepa.thought_flow_probe import Head, HeadThoughts, solve, trig_pair


def test_zero_residual_is_the_behaviour_law_at_any_step_count():
    head = Head(8, 4, True)
    y0 = torch.randn(5, 4)
    for nfe in (1, 8, 64):
        assert torch.equal(solve(head, torch.ones(5, 8), y0, 8.0, nfe), y0)


def test_path_keeps_unit_variance_with_no_mean_velocity():
    generator = torch.Generator().manual_seed(0)
    y0, y1 = torch.randn(400000, 2, generator=generator), torch.randn(400000, 2, generator=generator)
    t = torch.rand(400000, 1, generator=generator)
    y, u = trig_pair(y0, y1, t)
    assert abs(float(y.var()) - 1) < .01
    assert abs(float((u * y).mean())) < .01  # no linear slope of velocity on the point: r = 0 is the fixed point


def test_path_ends_at_the_recorded_noise():
    y0, y1 = torch.randn(3, 2), torch.randn(3, 2)
    assert torch.allclose(trig_pair(y0, y1, torch.ones(3, 1))[0], y1, atol=1e-6)
    assert torch.equal(trig_pair(y0, y1, torch.zeros(3, 1))[0], y0)


def test_mean_thoughts_control_keeps_answer_noise_and_drops_thought_noise():
    out = HeadThoughts(lambda h: h, None, 0.0, True, mean_thoughts=True)
    mu, eps = torch.zeros(2, 4), torch.ones(2, 4)
    assert torch.equal(out.noise("thought", mu, .5, eps), mu)
    assert torch.equal(out.noise("answer", mu, .5, eps), mu + .5 * eps)
