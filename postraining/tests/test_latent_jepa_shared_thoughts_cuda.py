"""Shared thoughts on static caches and CUDA graphs, the path a run takes (queue through mlq)."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa.text import episode_rollout
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, latent_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="static caches run on CUDA")


def test_static_shared_thoughts_equal_each_rows_own():
    model, decoder = latent_model()
    model, decoder = model.cuda().eval(), decoder.cuda()
    args = dict(slots=6, max_answer=6, think=True, think_positions=2, std=fixed_std(model).cuda(), group=4, answer_noise=False)
    with torch.no_grad():
        own = episode_rollout(model, decoder, PROMPTS, thought_noise=False, static_kv=True,
                              generator=torch.Generator("cuda").manual_seed(1), **args)
        for _ in range(2):  # the second replays the captured graphs
            shared = episode_rollout(model, decoder, PROMPTS, thought_noise=False, shared_thoughts=True, static_kv=True,
                                     generator=torch.Generator("cuda").manual_seed(1), **args)
            assert torch.allclose(own.prompt_latents, shared.prompt_latents, atol=1e-4)
            assert torch.equal(own.tokens, shared.tokens) and torch.equal(own.rewards, shared.rewards)
