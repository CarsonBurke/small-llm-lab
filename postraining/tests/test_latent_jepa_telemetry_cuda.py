"""The batched ``rollout_tags`` and multi-tensor ``adam_snrs`` on CUDA (the
multi-tensor kernels and the segment products run there) against their eager
references in ``test_latent_jepa_telemetry``, at the RL batch's shape."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.rl import adam_snrs, rollout_tags
from postraining.latent_jepa.telemetry import resolve
from postraining.tests.test_latent_jepa_rl_policy import FakePrompts, fake_rollout
from postraining.tests.test_latent_jepa_telemetry import assert_close_tags, eager_adam_snr, eager_rollout_tags

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")


def test_rollout_tags_match_the_eager_reads_on_cuda():
    g = torch.Generator().manual_seed(5)
    group, prompts = 16, FakePrompts([f"module_{i % 12:02d}" for i in (np.arange(64) * 7) % 64])
    rows = group * len(prompts)
    ro = fake_rollout([int(x) for x in torch.randint(0, 2, (rows,), generator=g)],
                      [int(x) for x in torch.randint(1, 33, (rows,), generator=g)], group=group)
    rewards = torch.rand(rows, generator=g)
    rewards[:group], rewards[group:2 * group] = 0.0, 1.0
    ro.rewards, ro.tokens, ro.valid = rewards.cuda(), ro.tokens.cuda(), ro.valid.cuda()
    assert_close_tags(resolve(rollout_tags(ro, prompts, V.END_ANSWER)), eager_rollout_tags(ro, prompts, V.END_ANSWER))


def test_adam_snrs_match_the_eager_reads_on_cuda():
    from postraining.tests.test_latent_jepa_rl import latent_model

    model, _ = latent_model()
    model = model.cuda()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    g = torch.Generator(device="cuda").manual_seed(1)
    for step in range(3):
        for i, p in enumerate(params):
            p.grad = torch.randn(p.shape, generator=g, device="cuda") if step or i % 3 else None
        opt.step()
    lists = {"all": params, "half": params[::2], "twice": params[:3] + params[:1]}
    snr = resolve(adam_snrs(opt, lists))
    assert list(snr) == list(lists)
    for name, group in lists.items():
        assert snr[name] == pytest.approx(eager_adam_snr(opt, group), rel=1e-6, abs=0)
