"""Verified drafts: free thoughts laid out as answer attempts, each with its own exact-match credit.

K = blocks (2 + width) thinking slots, each block the forced ``</think> <answer>`` encodings and then ``width`` free
latents, read as an answer exactly as the emitted one is (``marginal.py``). Block b's direct term is c_b grad q_b
through that block's own means, with every input held, so credit reaches a thought from the block that wrote it and
through no recorded latent. It omits each slot's effect on later slots, as the answer's direct term does. Inside the one
replay pass, a query's attention still sends gradient to the keys and values it reads, as every answer query's does.

``OracleDraftEnv``: the reader's controls. The first block's latents are the encoder's for the gold answer; below full
reliability, on the other prompts, for a same-module wrong gold answer, so copying blindly earns only the reliability.
With ``content="last_step"`` the block instead holds the expression's final reduction, its operands computed and its
result never written: the most a non-answer thought could hold. ``"last_step_foreign"`` holds another same-module prompt's,
that arm's matched control."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .build_step_bank import steps_of
from .chain_ceiling import EXPRESSION_MODULES, evaluate, parse, read_answer, verified
from .env import TextEnv
from .marginal import expected_exact_match
from .text import episode_rollout, parse_answer, think_columns

CLOSERS = 2


@dataclass(frozen=True)
class DraftLayout:
    blocks: int
    width: int
    reversed: bool = False  # each block writes its answer's text backwards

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
        return {"blocks": self.blocks, "width": self.width, "closers": CLOSERS, "reversed": self.reversed}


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


def residual_shares(q: list[Tensor]) -> list[Tensor]:
    """Each block's share of its prompt's credit: the chance that every earlier block missed, so a block is paid for what
    the blocks before it did not already get. The first block's share is one."""
    missed = torch.cat([torch.ones_like(q[0])[None], 1 - torch.stack(q[:-1])]).cumprod(0)
    return list(missed)


def specialist_shares(modules: list[str], blocks: int, device) -> list[Tensor]:
    """Each block's share of a row's credit: one for the block its module hashes to, zero for the rest."""
    owner = torch.tensor([zlib.crc32(m.encode()) % blocks for m in modules], device=device)
    return [(owner == b).float() for b in range(blocks)]


def draft_answers(ro, decoder, vocab, layout: DraftLayout) -> list[list[str | None]]:
    """Each row's parsed answer per block, each latent decoded by argmax as the emitted answer's projection is."""
    thoughts = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)]
    with torch.no_grad():
        ids = [decoder(thoughts[:, layout.latents(b)]).argmax(-1).cpu().tolist() for b in range(layout.blocks)]
    answers = [[parse_answer(vocab, ids[b][r]) for b in range(layout.blocks)] for r in range(thoughts.shape[0])]
    return [[a and a[::-1] for a in row] for row in answers] if layout.reversed else answers


def last_step(module: str, question: str, answer: str) -> str | None:
    """The question's final reduction, e.g. ``35 - 2``; None off the verified expression modules or if a step divides by zero."""
    tree = verified(question, answer) if module in EXPRESSION_MODULES else None
    steps = None if tree is None else steps_of(tree)
    return steps[-1][0] if steps and read_answer(steps[-1][1]) == read_answer(answer) else None


def step_leaks(step: str, answer: str) -> bool:
    """The final reduction already shows the answer up to sign, as in ``7 + 0``, ``0 - 7`` for -7, or ``5/3`` for 5/3."""
    tree, gold = parse(step), read_answer(answer)
    sizes = abs(evaluate(tree.left)), abs(evaluate(tree.right))
    return abs(gold) in sizes or (tree.op == "/" and sizes == (abs(gold.numerator), gold.denominator))


def near_miss(answer: str, drawn: int) -> str | None:
    """``answer`` with one digit changed, chosen by ``drawn``, never a new leading zero; None without a digit to change."""
    digits = [i for i, c in enumerate(answer) if c.isdigit()]
    if not digits:
        return None
    at = digits[drawn % len(digits)]
    choices = [d for d in "0123456789" if d != answer[at] and (d != "0" or at != digits[0] or len(digits) == 1)]
    return answer[:at] + choices[(drawn >> 8) % len(choices)] + answer[at + 1:]


class OracleDraftEnv(TextEnv):
    """``TextEnv`` with gold answers in block 0, so any panel it runs is contaminated by design: it asks whether a reader
    can use perfect content, never how accurate the policy is. Thoughts are noise-free, so a group's rows share them."""

    def __init__(self, *args, layout: DraftLayout, reliability: float = 1., near_miss: bool = False, own_foil: bool = False, deployed: bool = False, own_std: float = .1, content: str = "answer", **kwargs):
        super().__init__(*args, draft_period=layout.period, **kwargs)
        self.content, self.row_start = content, super().thought_row_start()
        if content != "answer":  # only these prompts have a block, so only they train the reader
            self.train = self.train.select([i for i, (m, q, a) in enumerate(zip(self.train.modules, self.train.questions, self.train.answers)) if last_step(m, q, a) is not None])
            modules = np.array(self.train.modules)
            self.by_module = {m: np.flatnonzero(modules == m) for m in sorted(set(self.train.modules))}
        self.layout, self.reliability, self.near_miss, self.own_foil = layout, reliability, near_miss, own_foil
        self.deployed, self.own_std = deployed, own_std  # deployed: block 0 is the policy's own answer and gold is never read

    def thought_row_start(self) -> int:
        """The full pool's, so a restricted pool's thought rows match the other oracle arms'."""
        return self.row_start

    def foreign_step(self, module: str, question: str, step: str) -> str:
        pool = self.by_module[module]
        drawn = zlib.crc32(question.encode())
        for at in range(drawn, drawn + len(pool)):
            j = int(pool[at % len(pool)])
            other = last_step(module, self.train.questions[j], self.train.answers[j])
            if other != step:
                return other
        raise ValueError(f"module {module} has one final reduction")

    def candidate(self, prompts, i: int, own: list[str | None] | None = None) -> list[int]:
        """Prompt ``i``'s block 0 answer ids, the choice fixed by its question: gold, or a wrong answer: the policy's own
        (``own``), a near miss, or another of its module's."""
        if self.deployed:
            return prompts.vocab.encode_batch([own[i] or ""])[0]
        question, gold = prompts.questions[i], prompts.answers[i]
        if self.content != "answer":
            step = last_step(prompts.modules[i], question, gold)
            if step is None:
                return []
            return prompts.vocab.encode_batch([step if self.content == "last_step" else self.foreign_step(prompts.modules[i], question, step)])[0]
        drawn = zlib.crc32(question.encode())
        if drawn / 2 ** 32 < self.reliability:
            return [*map(int, prompts.answer_ids[i])]
        if own is not None and own[i] is not None and own[i] != gold:
            return prompts.vocab.encode_batch([own[i]])[0]
        if (self.near_miss or own is not None) and (changed := near_miss(gold, drawn)) is not None:
            return prompts.vocab.encode_batch([changed])[0]
        pool = self.by_module[prompts.modules[i]]
        for at in range(drawn, drawn + len(pool)):
            j = int(pool[at % len(pool)])
            if self.train.answers[j] != gold:
                return [*map(int, self.train.answer_ids[j])]
        raise ValueError(f"module {prompts.modules[i]} has one answer")

    def rollout(self, model, decoder, prompts, *, group: int = 1, **kwargs):
        device = next(model.parameters()).device
        part = self.layout.latents(0)
        own = None
        if self.own_foil or self.deployed:
            seed = zlib.crc32(prompts.questions[0].encode())
            own = episode_rollout(model, decoder, prompts, slots=self.corpus.slots, max_answer=self.max_answer, noise_scale=self.own_std,
                                  generator=torch.Generator(device=device).manual_seed(seed)).answers
        gold = [[*self.candidate(prompts, i, own), prompts.vocab.end_answer][:self.layout.width] for i in range(len(prompts))]
        tokens = torch.full((len(gold), self.layout.width), prompts.vocab.pad, device=device)
        for i, row in enumerate(gold):
            tokens[i, :len(row)] = torch.tensor(row, device=device)
        valid = tokens != prompts.vocab.pad
        forced = torch.zeros(len(gold), self.layout.slots, model.cfg.latent_dim, device=device)
        forced[:, part] = model.encode(tokens, valid).float() * valid[..., None]
        override = torch.zeros(self.layout.slots, dtype=torch.bool, device=device)
        override[part] = True
        return super().rollout(model, decoder, prompts, group=group, think_forced=forced, think_override=override, **kwargs)
