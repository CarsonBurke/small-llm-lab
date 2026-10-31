"""The walk moves like NorMuon and its score separates a coherent gradient from noise."""

from __future__ import annotations

import torch

from postraining.latent_jepa.step_walk import StepWalk, walk_report


def test_coherent_gradient_scores_positive_and_noise_does_not():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(8, 8))
    signal = torch.randn(8, 8)
    coherent, noisy = StepWalk([p], {}, 1e-3, 0.0), StepWalk([p], {}, 1e-3, 0.0)
    for _ in range(100):
        coherent.ascend([signal])
        noisy.ascend([torch.randn(8, 8)])
    assert torch.equal(p, torch.zeros(8, 8))  # the probe's weights stay put
    reference = signal.flatten()[None].repeat(4, 1) + 0.01 * torch.randn(4, 64)
    slices, modules = [slice(0, 64)], {"m": [0]}
    good = walk_report(coherent.displacement(), modules, reference, slices, 1e-3, 100)["m"]
    bad = walk_report(noisy.displacement(), modules, reference, slices, 1e-3, 100)["m"]
    assert good["dot"] > 0 and good["dot"] > 5 * abs(bad["dot"])
    assert good["coherent_share"] > bad["coherent_share"]


def test_fused_splits_map_to_the_shadow():
    p = torch.nn.Parameter(torch.randn(6, 4))
    walk = StepWalk([p], {p: 3}, 1e-3, 0.0)
    walk.ascend([torch.ones(6, 4)])
    assert walk.displacement()[0].abs().sum() > 0
