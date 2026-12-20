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
    """Single-head or multi-head Product-Key Memory over ``n_heads * n_sub ** 2`` learned slots."""

    def __init__(
        self,
        dim: int,
        n_sub: int = 256,
        key_dim: int = 64,
        val_dim: int = 128,
        top_k: int = 8,
        n_heads: int = 1,
        values_fp32: bool = False,
        logit_out: int = 0,
    ):
        super().__init__()
        if n_sub < 2 or key_dim < 2 or val_dim < 2 or top_k < 1 or n_heads < 1:
            raise ValueError(
                f"invalid PKM dims: n_sub={n_sub}, key_dim={key_dim}, val_dim={val_dim}, top_k={top_k}, n_heads={n_heads}"
            )
        if top_k > n_sub * n_sub:
            raise ValueError(f"top_k={top_k} exceeds per-head slots {n_sub * n_sub}")
        if val_dim % n_heads != 0:
            raise ValueError(f"val_dim={val_dim} must be divisible by n_heads={n_heads}")
        self.dim = dim
        self.n_sub = n_sub
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.top_k = top_k
        self.n_heads = n_heads
        self.head_val_dim = val_dim // n_heads
        self.slots_per_head = n_sub * n_sub
        self.n_slots = n_heads * self.slots_per_head
        self.values_fp32 = values_fp32
        self.logit_out = logit_out
        out_dim = logit_out if logit_out > 0 else dim

        # Per-head half-queries produce additive scores over each head's n_sub x n_sub product.
        self.q_proj = Linear(dim, n_heads * 2 * key_dim, bias=False)
        # Keep keys 2D (n_heads * n_sub, key_dim) so Muon optimizes all heads (optim.py skips >2D!)
        # and exact shape matches legacy n_heads=1 checkpoints for strict=True compat.
        self.keys_0 = nn.Parameter(torch.empty(n_heads * n_sub, key_dim))
        self.keys_1 = nn.Parameter(torch.empty(n_heads * n_sub, key_dim))
        # Factored value table (fp32 optional for v8 to prevent bf16 ULP rounding stall at decaying LR).
        emb = nn.Embedding(self.n_slots, self.head_val_dim)
        self.values = emb.float() if values_fp32 else emb.bfloat16()
        self.val_proj = Linear(val_dim, out_dim, bias=False)
        self.gain = nn.Parameter(torch.zeros(out_dim))

    def reset_parameters(self, normal_init_fn) -> None:
        normal_init_fn(self.q_proj.weight)
        scale = 1.0 / math.sqrt(self.key_dim)
        self.keys_0.normal_(std=scale)
        self.keys_1.normal_(std=scale)
        self.values.weight.normal_()
        normal_init_fn(self.val_proj.weight)
        self.gain.zero_()

    def forward(self, z: Tensor, valid_slot: Tensor | None = None) -> Tensor:
        """Retrieve top-k associative values for every state in ``z: (B, M, D)``."""
        B, M, D = z.shape
        H = self.n_heads
        k_sub = min(self.top_k, self.n_sub)
        zf = z.float()
        q = self.q_proj(norm(zf).type_as(z)).float().view(B, M, H, 2 * self.key_dim)
        q0, q1 = q.chunk(2, dim=-1)  # (B, M, H, key_dim)
        # Exact cosine-stabilized half-key scores in [-8, 8] (no logit saturation).
        q0 = F.normalize(q0, dim=-1, eps=1e-6)
        q1 = F.normalize(q1, dim=-1, eps=1e-6)
        k0 = F.normalize(self.keys_0.float().view(H, self.n_sub, self.key_dim), dim=-1, eps=1e-6)
        k1 = F.normalize(self.keys_1.float().view(H, self.n_sub, self.key_dim), dim=-1, eps=1e-6)
        s0 = torch.einsum("bmhk,hnk->bmhn", q0, k0) * 8.0  # (B, M, H, n_sub)
        s1 = torch.einsum("bmhk,hnk->bmhn", q1, k1) * 8.0

        v0, i0 = torch.topk(s0, k=k_sub, dim=-1)  # (B, M, H, k_sub)
        v1, i1 = torch.topk(s1, k=k_sub, dim=-1)

        # Combine top-(k_sub x k_sub) candidate pairs per head and keep global top_k.
        cand_scores = (v0.unsqueeze(-1) + v1.unsqueeze(-2)).reshape(B, M, H, k_sub * k_sub)
        cand_idx = (i0.unsqueeze(-1) * self.n_sub + i1.unsqueeze(-2)).reshape(B, M, H, k_sub * k_sub)
        top_scores, top_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)
        head_base = (torch.arange(H, device=z.device, dtype=torch.long) * self.slots_per_head).view(1, 1, H, 1)
        top_idx = torch.gather(cand_idx, dim=-1, index=top_pos) + head_base  # (B, M, H, top_k)
        weights = F.softmax(top_scores, dim=-1)  # (B, M, H, top_k), fp32

        # Exact fp32 weighted retrieval (avoids F.embedding_bag bf16 compile quirks).
        vals = F.embedding(top_idx, self.values.weight).float()  # (B, M, H, top_k, head_val_dim)
        retrieved = (vals * weights.unsqueeze(-1)).sum(dim=-2).reshape(B, M, self.val_dim)
        retrieved = norm(retrieved)
        out = self.val_proj(retrieved.type_as(z)).float()
        delta = self.gain.float() * out
        if self.logit_out > 0:
            if valid_slot is not None:
                delta = delta * valid_slot[None, :, None].float() if valid_slot.ndim == 1 else delta * valid_slot.unsqueeze(-1).float()
            return delta
        delta = delta.type_as(z)
        if valid_slot is not None:
            delta = delta * valid_slot[None, :, None].type_as(delta) if valid_slot.ndim == 1 else delta * valid_slot.unsqueeze(-1).type_as(delta)
        return z + delta
