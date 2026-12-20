"""Content-addressed Product-Key Memory (PKM) for `hnet3`.

Replaces lossy random-hashed word tables with a learned, query-addressed
associative memory of ``n_sub ** 2`` slots (e.g. ``256 ** 2 = 65,536`` slots,
larger than GPT-2's 50k vocabulary) queried directly from the main trunk state
``z_k`` in ``O(n_sub)`` dot products (<0.2M FLOPs/byte on packed chunks).

Follows the `v3` stability contract:
- Values live in low-rank ``val_dim`` (e.g. 128) stored in ``bfloat16``.
- ``norm()`` is applied strictly BEFORE the projection ``val_dim -> dim`` so
  ``bf16`` AdamW table growth cannot amplify Muon projection gradients.
- Output enters via a zero-initialized residual ``gain`` so step 0 is exact identity.
- Strictly point-wise in ``z_k``, preserving 100% causality and document isolation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pretraining.engine.layers import Linear, norm


class ProductKeyMemory(nn.Module):
    """Single-head or multi-head Product-Key Memory over ``n_sub ** 2`` learned slots."""

    def __init__(
        self,
        dim: int,
        n_sub: int = 256,
        key_dim: int = 64,
        val_dim: int = 128,
        top_k: int = 8,
    ):
        super().__init__()
        if n_sub < 2 or key_dim < 2 or val_dim < 2 or top_k < 1:
            raise ValueError(f"invalid PKM dims: n_sub={n_sub}, key_dim={key_dim}, val_dim={val_dim}, top_k={top_k}")
        if top_k > n_sub * n_sub:
            raise ValueError(f"top_k={top_k} exceeds total slots {n_sub * n_sub}")
        self.dim = dim
        self.n_sub = n_sub
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.n_slots = n_sub * n_sub

        # Two half-queries produce additive scores over the n_sub x n_sub Cartesian product.
        self.q_proj = Linear(dim, 2 * key_dim, bias=False)
        self.keys_0 = nn.Parameter(torch.empty(n_sub, key_dim))
        self.keys_1 = nn.Parameter(torch.empty(n_sub, key_dim))
        # Factored value table (in lookup_tables -> AdamW) + norm-guarded projection (Muon).
        self.values = nn.Embedding(self.n_slots, val_dim).bfloat16()
        self.val_proj = Linear(val_dim, dim, bias=False)
        self.gain = nn.Parameter(torch.zeros(dim))

    def reset_parameters(self, normal_init_fn) -> None:
        normal_init_fn(self.q_proj.weight)
        scale = 1.0 / math.sqrt(self.key_dim)
        self.keys_0.normal_(std=scale)
        self.keys_1.normal_(std=scale)
        self.values.weight.normal_()
        normal_init_fn(self.val_proj.weight)
        self.gain.zero_()

    def forward(self, z: Tensor, valid_slot: Tensor | None = None) -> Tensor:
        """Retrieve top-k associative values for every chunk state in ``z: (B, M, D)``."""
        B, M, D = z.shape
        k_sub = min(self.top_k, self.n_sub)
        zf = z.float()
        q = self.q_proj(norm(zf).type_as(z)).float()
        q0, q1 = q.chunk(2, dim=-1)
        # Exact cosine-stabilized half-key scores in [-8, 8] (no logit saturation).
        q0 = F.normalize(q0, dim=-1, eps=1e-6)
        q1 = F.normalize(q1, dim=-1, eps=1e-6)
        k0 = F.normalize(self.keys_0.float(), dim=-1, eps=1e-6)
        k1 = F.normalize(self.keys_1.float(), dim=-1, eps=1e-6)
        s0 = (q0 @ k0.t()) * 8.0  # (B, M, n_sub)
        s1 = (q1 @ k1.t()) * 8.0  # (B, M, n_sub)

        v0, i0 = torch.topk(s0, k=k_sub, dim=-1)  # (B, M, k_sub)
        v1, i1 = torch.topk(s1, k=k_sub, dim=-1)  # (B, M, k_sub)

        # Combine top-(k_sub x k_sub) candidate pairs and keep global top_k.
        cand_scores = (v0.unsqueeze(-1) + v1.unsqueeze(-2)).reshape(B, M, k_sub * k_sub)
        cand_idx = (i0.unsqueeze(-1) * self.n_sub + i1.unsqueeze(-2)).reshape(B, M, k_sub * k_sub)
        top_scores, top_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)
        top_idx = torch.gather(cand_idx, dim=-1, index=top_pos)  # (B, M, top_k)
        weights = F.softmax(top_scores, dim=-1)  # (B, M, top_k), fp32

        # Exact fp32 weighted retrieval (avoids F.embedding_bag bf16 compile quirks).
        vals = F.embedding(top_idx, self.values.weight).float()  # (B, M, top_k, val_dim)
        retrieved = (vals * weights.unsqueeze(-1)).sum(dim=-2)  # (B, M, val_dim)
        retrieved = norm(retrieved)
        out = self.val_proj(retrieved.type_as(z)).float()
        delta = (self.gain.float() * out).type_as(z)
        if valid_slot is not None:
            delta = delta * valid_slot[None, :, None].type_as(delta) if valid_slot.ndim == 1 else delta * valid_slot.unsqueeze(-1).type_as(delta)
        return z + delta
