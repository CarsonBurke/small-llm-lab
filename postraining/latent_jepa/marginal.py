"""The exact-match reward of the categorical prototype decoder, marginalized
over its token draws.

The latent policy feeds back z, never the decoded token, so given a row's
answer latents z_1..z_H the tokens are independent draws t_j ~ Cat(. | z_j)
and the rollout's latents do not depend on them. The reward is exact string
match of the bytes before the first ``</answer>`` (``text.grade``; any
segmentation of the gold bytes into text tokens counts, as ``env.recoverable``
admits). Its expectation over the token draws is then a sum over the paths
of a byte lattice of the gold answer:

  E[R | z] = sum_j alpha_j[n] p_j(</answer>),
  alpha_0[0] = 1,  alpha_{j+1}[b'] = sum over text tokens v with bytes
               gold[b:b'] of alpha_j[b] p_j(v),

where alpha_j[b] is the probability that the first j tokens spell exactly
the first b of the gold answer's n bytes, and only slots the row has
(``valid``) take part. A correct answer takes at most n text tokens and its
``</answer>``, so every slot past n + 1 leaves E[R | z] unchanged: the
rollout's latents run to ``horizon`` = n + 1 slots (or the row's window),
whatever any decoded token is.

E[R | z] is the expected reward of the sampled decoder policy exactly, with
no token-draw noise in it, and differentiable in the decoder: the gradient
of E[R] with respect to the prototypes is E_z[grad E[R | z]], with no
likelihood ratio. Probabilities run in float64; a path below its range
contributes zero, as its gradient effectively does. The recursion is
dense contractions, deterministic on CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from . import vocab as V
from .telemetry import to_device


@dataclass
class AnswerLattice:
    """Each row's gold-answer byte lattice, edges padded to E: an edge goes
    from byte offset ``src`` to ``dst`` by text token ``token``."""

    src: Tensor  # (B, E)
    dst: Tensor  # (B, E)
    token: Tensor  # (B, E)
    edge: Tensor  # (B, E) real edges
    length: Tensor  # (B,) gold bytes n
    end_answer: int
    max_length: int  # max(length), held on the host

    @property
    def horizon(self) -> Tensor:
        """(B,) the slots that can matter: n text tokens at most, then ``</answer>``."""
        return self.length + 1


class LatticeBuilder:
    """Builds ``AnswerLattice`` rows for a vocabulary's text tokens."""

    def __init__(self, vocab: V.Vocabulary):
        self.end_answer = vocab.end_answer
        ids: dict[bytes, list[int]] = {}
        for token in range(vocab.text_ids):
            piece = vocab.token_bytes(token)
            if not piece:
                # An empty token could pad a correct spelling anywhere: no lattice, and no n + 1 horizon.
                raise ValueError(f"text token {token} has no bytes")
            ids.setdefault(piece, []).append(token)
        self.ids = {piece: tuple(tokens) for piece, tokens in ids.items()}
        self.longest = max(map(len, self.ids))
        self.edges = lru_cache(maxsize=1 << 16)(self._edges)

    def _edges(self, gold: bytes) -> tuple[tuple[int, int, int], ...]:
        out = []
        for start in range(len(gold)):
            for end in range(start + 1, min(len(gold), start + self.longest) + 1):
                out.extend((start, end, token) for token in self.ids.get(gold[start:end], ()))
        return tuple(out)

    def __call__(self, answers: list[str], device) -> AnswerLattice:
        golds = [a.encode("utf-8") for a in answers]
        edges = [self.edges(g) for g in golds]
        width = max(1, max(map(len, edges)))
        table = torch.zeros(len(golds), width, 3, dtype=torch.long)
        edge = torch.zeros(len(golds), width, dtype=torch.bool)
        for r, row in enumerate(edges):
            if row:
                table[r, :len(row)] = torch.tensor(row)
                edge[r, :len(row)] = True
        # Pinned, non-blocking copies: building a batch's lattices never waits on the device.
        table, edge = to_device(table, device), to_device(edge, device)
        length = to_device(torch.tensor([len(g) for g in golds], dtype=torch.long), device)
        return AnswerLattice(table[..., 0], table[..., 1], table[..., 2], edge, length, self.end_answer,
                             max(map(len, golds)))


def expected_exact_match(logp: Tensor, valid: Tensor, lattice: AnswerLattice) -> Tensor:
    """(B,) E[R | z]: the probability that tokens drawn independently from
    ``logp`` (B, A, V), the decoder's log softmax at each answer slot,
    spell exactly the gold answer and then ``</answer>`` within the row's
    ``valid`` (B, A) slots (a prefix of each row), in float64."""
    rows, slots, _ = logp.shape
    if valid.shape != (rows, slots):
        raise ValueError("valid marks the answer slots of logp")
    edge_p = logp.gather(-1, lattice.token[:, None, :].expand(rows, slots, -1)).double().exp() * lattice.edge[:, None, :]
    stop_p = logp[..., lattice.end_answer].double().exp()
    offsets = lattice.max_length + 1
    # Each edge's destination one-hot (B, E, N): a contraction, not an atomic
    # scatter, so the sum is deterministic (exact resume).
    into = F.one_hot(lattice.dst, offsets).double()
    alpha = F.one_hot(torch.zeros(rows, dtype=torch.long, device=logp.device), offsets).double()
    total = torch.zeros(rows, dtype=torch.float64, device=logp.device)
    full = lattice.length[:, None]
    for j in range(slots):
        live = valid[:, j]
        total = total + torch.where(live, alpha.gather(1, full)[:, 0] * stop_p[:, j], 0.0)
        step = torch.einsum("be,ben->bn", alpha.gather(1, lattice.src) * edge_p[:, j], into)
        alpha = torch.where(live[:, None], step, torch.zeros_like(step))
    return total
