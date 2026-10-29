"""The batched ``rollout_tags`` on CUDA (the segment products run there)
against its eager reference in ``test_latent_jepa_telemetry``, at the RL
batch's shape."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.rl import rollout_tags
from postraining.latent_jepa.telemetry import resolve
from postraining.tests.test_latent_jepa_rl_policy import FakePrompts, fake_rollout
from postraining.tests.test_latent_jepa_telemetry import assert_close_tags, eager_rollout_tags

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

