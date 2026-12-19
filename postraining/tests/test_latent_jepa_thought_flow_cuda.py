"""FM2's compiled head fit and thought map on CUDA (queue through mlq)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa.thought_flow_probe import HeadThoughts, fit_head


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fit_moves_weighted_rows_and_thought_map_uses_the_head():
    device = torch.device("cuda")
    hs = torch.randn(40000, 8, device=device).half()
    ys = torch.randn(40000, 4, device=device).half()
    weights = (ys[:, 0].float() > 0).float()  # winners have positive first coordinate
    args = SimpleNamespace(head_lr=1e-3, head_steps=1000, head_batch=2048)
    for flow in (False, True):
        head, fit = fit_head(hs, ys, weights, args, flow=flow, seed=0, device=device)
        assert fit["held_loss"] < fit["held_loss_at_zero_residual"]
        out = HeadThoughts(lambda h: h, head, 1.0, True, nfe=8)
        out(hs[:2000].float())
        mu = torch.zeros(2000, 4, device=device)
        z = out.noise("thought", mu, 1.0, torch.randn(2000, 4, device=device))
        assert 0.3 < float(z[:, 0].mean()) < 1.1  # half-normal mean .8: the head moved the law in the winners' direction
        assert abs(float(z[:, 1].mean())) < .2
        det = HeadThoughts(lambda h: h, head, 1.0, False, nfe=8)
        det(hs[:2000].float())
        assert float(det.noise("thought", mu, 1.0, torch.zeros(2000, 4, device=device))[:, 0].mean()) > .3
