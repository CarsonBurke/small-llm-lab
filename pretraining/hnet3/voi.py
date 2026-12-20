"""Calibrated Value-of-Information (VoI) regressor & disjoint counterfactual probes.

Implements Rank #1 from the `44035` empirical ground-truth audit:
- `VoIRegressor`: lightweight MLP on detached ``[h_t, h_t - h_{t-1}, log1p(dt)/4]``
  predicting exact ``H``-byte counterfactual Value-of-Information in **nats/chunk**.
  Trained with AdamW-benign Huber loss (zero sign-bias catastrophe, zero soft-shrinkage
  cheating, zero moving-quantile ratchet, zero inference probe cost).
- `compute_causal_dt`: fully vectorized GPU distance since the last boundary
  (zero Python loops, strict document isolation).
- `sample_disjoint_probes`: vectorized 50/50 stratified fired/unfired sampling
  across random-offset non-overlapping bins of width ``spacing >= 2 * horizon``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pretraining.engine.layers import Linear, normal_init


def compute_causal_dt(marks: Tensor, doc_starts: Tensor) -> Tensor:
    """Return ``(B, L)`` float distance since the most recent ``marks | doc_starts``."""
    B, L = marks.shape
    pos = torch.arange(L, device=marks.device, dtype=torch.long).unsqueeze(0).expand(B, L)
    reset = marks | doc_starts
    marked = torch.where(reset, pos, pos.new_full((), -1))
    last = marked.cummax(dim=-1).values
    return (pos - last).clamp(min=0).float()


class VoIRegressor(nn.Module):
    """Detached scalar regressor predicting exact counterfactual VoI in nats."""

    def __init__(self, dim: int, hidden_dim: int = 128):
        super().__init__()
        self.dim = dim
        self.hidden = Linear(2 * dim + 1, hidden_dim)
        self.out = Linear(hidden_dim, 1)

    @torch.no_grad()
    def reset(self, init_bias: float = 0.5) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        normal_init(self.out.weight)
        self.out.bias.fill_(init_bias)

    def forward(self, h: Tensor, doc_starts: Tensor, dt: Tensor | None = None) -> Tensor:
        hd = h.detach()
        B, L, D = hd.shape
        h_prev = torch.cat([hd.new_zeros(B, 1, D), hd[:, :-1]], dim=1)
        h_prev = torch.where(doc_starts.unsqueeze(-1), hd.new_zeros(()), h_prev)
        if dt is None:
            dt_feat = hd.new_zeros(B, L, 1, dtype=torch.float32)
        else:
            dt_feat = (torch.log1p(dt.detach().float()) / 4.0).unsqueeze(-1)
        feat = torch.cat([hd.float(), (hd - h_prev).float(), dt_feat], dim=-1).type_as(self.hidden.weight)
        return self.out(F.gelu(self.hidden(feat))).float().squeeze(-1)


@torch.no_grad()
def sample_disjoint_probes(
    ends: Tensor,
    valid: Tensor,
    horizon: int,
    spacing: int,
    pre_window: int = 16,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample 1 candidate per disjoint bin (50/50 stratified fired vs unfired).

    Each bin has width ``W = min(L, spacing)`` with eligible range
    ``[pre_w, W - H)``, guaranteeing consecutive flips are separated by
    ``>= H + pre_w + 1`` bytes so causal ``H``-byte attribution windows and
    pre-flip baseline drift windows NEVER overlap.
    Returns ``(b_idx, t_idx, is_fired)`` 1D tensors of valid probed positions.
    """
    B, L = ends.shape
    device = ends.device
    W = min(L, max(2, spacing))
    H = min(horizon, max(1, W // 2))
    pre_w = min(max(0, pre_window), max(0, W - H - 1))
    elig_w = W - H - pre_w
    if elig_w < 1:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        return empty_l, empty_l, torch.empty(0, dtype=torch.bool, device=device)

    off_hi = max(1, min(W, L - W + 1))
    off = int(torch.randint(0, off_hi, (), generator=generator, device=device).item()) if L > W else 0
    n_bins = (L - off) // W
    if n_bins < 1:
        off = 0
        n_bins = L // W
    if n_bins < 1:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        return empty_l, empty_l, torch.empty(0, dtype=torch.bool, device=device)

    bin_starts = off + torch.arange(n_bins, device=device, dtype=torch.long) * W + pre_w  # (n_bins,)
    pos = bin_starts[:, None] + torch.arange(elig_w, device=device, dtype=torch.long)[None, :]  # (n_bins, elig_w)
    pos_b = pos.unsqueeze(0).expand(B, n_bins, elig_w)
    ends_b = ends.gather(1, pos_b.reshape(B, -1)).view(B, n_bins, elig_w)
    val_b = valid.gather(1, pos_b.reshape(B, -1)).view(B, n_bins, elig_w)

    fire_b = ends_b & val_b
    unfire_b = (~ends_b) & val_b
    has_fire = fire_b.any(dim=-1)
    has_unfire = unfire_b.any(dim=-1)
    has_any = has_fire | has_unfire

    coin = torch.rand(B, n_bins, generator=generator, device=device) < 0.5
    choose_fire = torch.where(has_fire & has_unfire, coin, has_fire)
    mask = torch.where(choose_fire.unsqueeze(-1), fire_b, unfire_b)

    scores = torch.rand(B, n_bins, elig_w, generator=generator, device=device)
    scores = torch.where(mask, scores, scores.new_full((), -1.0))
    pick = scores.argmax(dim=-1)  # (B, n_bins)
    t_all = pos_b.gather(2, pick.unsqueeze(-1)).squeeze(-1)  # (B, n_bins)
    b_all = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, n_bins)

    keep = has_any
    return b_all[keep], t_all[keep], choose_fire[keep]


@torch.no_grad()
def sample_disjoint_shift_probes(
    ends: Tensor,
    valid: Tensor,
    doc_starts: Tensor,
    horizon: int,
    spacing: int,
    pre_window: int = 16,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample paired boundary-shift moves ``(t_src -> t_dst)`` across disjoint bins.

    Breaks the 1-flip Nash trap (e.g. ``The c|at`` -> ``The |cat`` at zero extra
    compute): picks a fired byte ``t_src`` and a same-doc, valid, unfired neighbor
    ``t_dst = t_src + dir`` (``dir in {-1, +1}``, 50/50 left vs right). Guarantees
    every pair's ``[min(t_src, t_dst), min(t_src, t_dst) + H)`` window and pre-flip
    drift window are strictly disjoint across neighboring bins.
    Returns ``(b_idx, t_src, t_dst)`` 1D tensors.
    """
    B, L = ends.shape
    device = ends.device
    W = min(L, max(4, spacing))
    H = min(horizon, max(1, W // 2))
    pre_w = min(max(0, pre_window), max(0, W - H - 2))
    # Reserve 1 byte on left (for dir=-1) and 1 byte on right (for dir=+1) inside bin.
    elig_w = W - H - pre_w - 2
    if elig_w < 1 or L < 3:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        return empty_l, empty_l, empty_l

    off_hi = max(1, min(W, L - W + 1))
    off = int(torch.randint(0, off_hi, (), generator=generator, device=device).item()) if L > W else 0
    n_bins = (L - off) // W
    if n_bins < 1:
        off = 0
        n_bins = L // W
    if n_bins < 1:
        empty_l = torch.empty(0, dtype=torch.long, device=device)
        return empty_l, empty_l, empty_l

    doc_id = doc_starts.long().cumsum(-1)
    bin_starts = off + torch.arange(n_bins, device=device, dtype=torch.long) * W + pre_w + 1
    pos = bin_starts[:, None] + torch.arange(elig_w, device=device, dtype=torch.long)[None, :]  # (n_bins, elig_w)
    pos_b = pos.unsqueeze(0).expand(B, n_bins, elig_w)
    flat_pos = pos_b.reshape(B, -1)
    flat_l = (pos_b - 1).reshape(B, -1)
    flat_r = (pos_b + 1).reshape(B, -1)

    ends_c = ends.gather(1, flat_pos).view(B, n_bins, elig_w)
    val_c = valid.gather(1, flat_pos).view(B, n_bins, elig_w)
    doc_c = doc_id.gather(1, flat_pos).view(B, n_bins, elig_w)

    can_l = ends_c & val_c & (~ends.gather(1, flat_l).view(B, n_bins, elig_w)) & valid.gather(1, flat_l).view(B, n_bins, elig_w) & (doc_id.gather(1, flat_l).view(B, n_bins, elig_w) == doc_c)
    can_r = ends_c & val_c & (~ends.gather(1, flat_r).view(B, n_bins, elig_w)) & valid.gather(1, flat_r).view(B, n_bins, elig_w) & (doc_id.gather(1, flat_r).view(B, n_bins, elig_w) == doc_c)

    has_l = can_l.any(dim=-1)
    has_r = can_r.any(dim=-1)
    has_any = has_l | has_r
    coin = torch.rand(B, n_bins, generator=generator, device=device) < 0.5
    choose_l = torch.where(has_l & has_r, coin, has_l)
    mask = torch.where(choose_l.unsqueeze(-1), can_l, can_r)

    scores = torch.rand(B, n_bins, elig_w, generator=generator, device=device)
    scores = torch.where(mask, scores, scores.new_full((), -1.0))
    pick = scores.argmax(dim=-1)
    t_src = pos_b.gather(2, pick.unsqueeze(-1)).squeeze(-1)
    t_dst = torch.where(choose_l, t_src - 1, t_src + 1)
    b_all = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, n_bins)

    return b_all[has_any], t_src[has_any], t_dst[has_any]
