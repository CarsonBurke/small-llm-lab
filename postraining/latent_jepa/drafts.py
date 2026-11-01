"""Verified drafts: free thoughts laid out as answer attempts, each with its own exact-match credit.

K = blocks (2 + width) thinking slots, each block the forced ``</think> <answer>`` encodings and then ``width`` free
latents, read as an answer exactly as the emitted one is (``marginal.py``). Block b's direct term is c_b grad q_b
through that block's own means, with every input held, so credit reaches a thought from the block that wrote it and
never crosses a slot boundary. It omits each slot's effect on later slots, as the answer's direct term does."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .marginal import expected_exact_match
from .text import parse_answer, think_columns

CLOSERS = 2


@dataclass(frozen=True)
class DraftLayout:
    blocks: int
    width: int

    def __post_init__(self):
        if self.blocks < 1 or self.width < 1:
            raise ValueError("drafts take at least one block of at least one latent")

    @property
    def period(self) -> int:
        return CLOSERS + self.width

    @property
    def slots(self) -> int:
        return self.blocks * self.period

    def latents(self, block: int) -> slice:
        """Block ``block``'s free latents among the K thinking slots."""
        start = block * self.period + CLOSERS
        return slice(start, start + self.width)

    def row_offsets(self, device=None) -> Tensor:
        """(K,) each slot's offset in its block: the text-table row it copies is the first closer's plus this."""
        return torch.arange(self.slots, device=device) % self.period

    def contract(self) -> dict:
        return {"blocks": self.blocks, "width": self.width, "closers": CLOSERS}


def draft_q(mu: Tensor, sigma: Tensor, ro, decoder, lattice, layout: DraftLayout, block: int) -> Tensor:
    """(B,) block ``block``'s E[R | z], differentiable in its means at the rollout's noise, every input held."""
    part = layout.latents(block)
    z = mu[:, part] + sigma[:, part] * ro.think_noise[:, part]
    if torch.is_grad_enabled():
        drawn = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)][:, part]
        gap = float(((z.detach() - drawn) / sigma[:, part]).abs().max())
        if gap > .1:
            raise ValueError(f"the replayed draft latents differ from the rollout's by {gap} noise scales")
    valid = torch.arange(layout.width, device=z.device)[None] < lattice.horizon[:, None]
    return expected_exact_match(decoder(z).float().log_softmax(-1), valid, lattice)


def draft_answers(ro, decoder, vocab, layout: DraftLayout) -> list[list[str | None]]:
    """Each row's parsed answer per block, each latent decoded by argmax as the emitted answer's projection is."""
    thoughts = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)]
    with torch.no_grad():
        ids = [decoder(thoughts[:, layout.latents(b)]).argmax(-1).cpu().tolist() for b in range(layout.blocks)]
    return [[parse_answer(vocab, ids[b][r]) for b in range(layout.blocks)] for r in range(thoughts.shape[0])]
