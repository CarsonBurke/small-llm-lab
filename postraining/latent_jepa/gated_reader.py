"""Full-history thinking read through zero-initial gates, from a frozen writer: the thoughts come from a checkpoint
that does not train, so their density does not depend on the reader's parameters and dropping their scores from the
update is exact, and the answer's queries attend them in a softmax of their own (``Block.add_thought_gate``). Every
thought stays readable. At zero gates a run is the K=0 policy on K=0 positions, so what training does from there
is the reader's own choice to read."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from .env import TextEnv
from .text import Episodes, episode_rollout, think_columns

WRITER_POSITIONS = 8


def load_policy(path: Path, base, decoder, std_head, device) -> dict:
    """Weights of a latent RL checkpoint into ``base``, ``decoder`` and ``std_head``; returns the state."""
    state = torch.load(path, map_location=device, weights_only=False)
    contract = state["contract"]
    if contract["stage"] != "rl" or contract["arm"] != "latent":
        raise SystemExit(f"{path}: not a latent RL checkpoint")
    base.load_state_dict(state["actor"])
    std_head.load_state_dict(state["thought_std"])
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    return state


def frozen_writer(path: Path, base, decoder, std_head, device) -> tuple:
    actor, dec, std = (copy.deepcopy(m).eval().requires_grad_(False) for m in (base, decoder, std_head))
    load_policy(path, actor, dec, std, device)
    return actor, dec, std


class GatedEnv(TextEnv):
    """``TextEnv`` whose free thoughts are the writer's: thoughts at K=8's positions as it wrote them, the reader's
    forced tail and answers on K=0's. Reader rollouts run on dict caches, which carry the gated attention."""

    gated = True

    def __init__(self, corpus, max_answer: int, think: int, writer: tuple):
        super().__init__(corpus, max_answer, think=think, think_positions=0)
        self.writer = writer

    @property
    def static_kv(self) -> bool:
        return False

    @static_kv.setter
    def static_kv(self, value: bool) -> None:
        pass

    def rollout_thoughts(self, prompts: Episodes, *, std=None, generator: torch.Generator | None = None, group: int = 1):
        actor, dec, writer_std = self.writer
        with torch.no_grad():
            written = episode_rollout(actor, dec, prompts, slots=self.slots, max_answer=1, think=True,
                                      think_positions=WRITER_POSITIONS, std=None if std is None else writer_std,
                                      generator=generator, group=group, static_kv=True)
        return written.prompt_latents[:, think_columns(written.prompt_latents.shape[1], self.think)]

    def rollout(self, model, decoder, prompts: Episodes, *, std=None, generator: torch.Generator | None = None,
                group: int = 1, **kwargs):
        forced = self.rollout_thoughts(prompts, std=std, generator=generator, group=group)
        every = torch.ones(self.think, dtype=torch.bool, device=forced.device)
        return super().rollout(model, decoder, prompts, std=std, generator=generator, group=group,
                               think_forced=forced, think_override=every, **kwargs)


def add_gates(actor, period: int | None = None) -> None:
    for block in actor.predictor.blocks:
        block.add_thought_gate(period)
    actor.to(next(actor.parameters()).device)


