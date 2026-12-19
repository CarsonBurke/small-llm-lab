"""Layers for an ensemble of independent members trained as one model.

Every parameter has a leading member dimension E. Inputs and outputs are
folded: ``(E * N, ...)`` with member 0's N rows first, so code between the
layers can treat all members' rows as one batch. Each layer applies a member's
weights to that member's rows only. With E = 1 they are the ordinary layers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def by_member(x: torch.Tensor, members: int) -> torch.Tensor:
    """(E * N, ...) -> (E, N, ...)."""
    if x.shape[0] % members:
        raise ValueError(f"{x.shape[0]} rows do not fold into {members} members")
    return x.view(members, x.shape[0] // members, *x.shape[1:])


def member_means(x: torch.Tensor, members: int) -> torch.Tensor:
    """Mean of each member's elements, (E,)."""
    return by_member(x, members).flatten(1).mean(1)


def member_generator(seed: int) -> torch.Generator:
    """A member's init stream: a CPU generator, so its init does not depend on the device."""
    return torch.Generator().manual_seed(seed)


@torch.no_grad()
def normal_(t: torch.Tensor, std: float, gen: torch.Generator) -> None:
    """Fill ``t`` with N(0, std^2) draws from ``gen``."""
    t.copy_(torch.randn(t.shape, generator=gen, dtype=torch.float64).mul_(std))


class EnsembleLinear(nn.Module):
    def __init__(self, members: int, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(members, out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        E, out_features, in_features = self.weight.shape
        rows = by_member(x, E).reshape(E, -1, in_features)
        y = torch.baddbmm(self.bias[:, None], rows, self.weight.mT) if self.bias is not None else rows @ self.weight.mT
        return y.view(*x.shape[:-1], out_features)


class EnsembleLayerNorm(nn.Module):
    def __init__(self, members: int, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(members, d))
        self.bias = nn.Parameter(torch.zeros(members, d))

    @torch.no_grad()
    def reset_member(self, e: int) -> None:
        self.weight[e].fill_(1.0)
        self.bias[e].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        E, d = self.weight.shape
        y = by_member(F.layer_norm(x, (d,), eps=self.eps), E)
        shape = (E,) + (1,) * (y.dim() - 2) + (d,)
        return (y * self.weight.view(shape) + self.bias.view(shape)).view(x.shape)


class EnsembleEmbedding(nn.Module):
    def __init__(self, members: int, num_embeddings: int, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, num_embeddings, d))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        E, V, d = self.weight.shape
        rows = by_member(idx, E).reshape(E, -1)
        # Offsetting each member's indices into the flattened table is one gather.
        flat = (rows + torch.arange(E, device=idx.device)[:, None] * V).view(-1)
        return F.embedding(flat, self.weight.view(E * V, d)).view(*idx.shape, d)
