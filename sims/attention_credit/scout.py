"""A scout scorer: credit for keys the read does not reach, from aggregated evidence.

Two facts from the sweeps motivate it (README, "Findings"):

* A rule that sharpens on one row's first-order advantages commits on noise.
  With frozen superposed embeddings the answer key's advantage is only about
  1.2 standard deviations above the other keys', so ``posterior_cal`` at beta
  above 1 collapses onto wrong keys from scratch.
* A rule whose credit is proportional to the read cannot leave a saturated
  shortcut: with the answer key 30 nats down, ``a A`` is zero in float.

The evidence that does identify the answer is shared across rows: the cue
matches the key's previous token in every retrieval query. The scout is a
separate bilinear scorer per head, ``s_hat = q' k'^T / sqrt(dh)``, on the
read's own (detached) input features, trained by uniform-weight least squares
to predict every key's first-order advantage ``A_j`` (free in dense
attention's backward). Regression pools rows, so its prediction estimates
``E[A_j | features]``, and the uniform weight means a buried key is learned
about as fast as a read one. Its prediction then supplies the read's
exploration credit (credit.py, score rule ``scout``):

    dS = a (g - gbar) + (softmax(tau log a) - softmax(tau log a + beta s_hat)) / N

The first term is the exact gradient. The second pulls the read toward keys
the scout expects to help, with a prior over keys tempered by ``tau``
(``prior_power``): at tau = 0 a buried key's credit does not depend on how
little it is read. It vanishes where ``s_hat`` is flat. At the Bayes optimum (p = p* on every
row) ``E[A_j] = 0`` for every key, so the regression target and the term go to
zero there. At a capacity-limited stationary point of the exact gradient
``E[A_j | features]`` need not be zero, so the term need not vanish: that is
the point when the read is stuck on a shortcut, but it means the scout does not
keep the exact gradient's other fixed points. Its misfit is also a slowly
fitted, shared error used directly as a gradient, so judge it on final excess
and late drift, not only on speed (``scout_pull_share`` telemetry).

The scout never changes what is read, so exploring costs the read nothing.
"""

from __future__ import annotations

import torch
from torch import nn

from .ensemble import EnsembleLinear, by_member, member_generator, normal_

SCOUT_SEED_OFFSET = 30_000_001  # its init stream, apart from the model's


class Scout(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_head: int, seeds: tuple[int, ...] = (0,)):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        E = len(seeds)
        self.wq = EnsembleLinear(E, d_model, n_heads * d_head, bias=False)
        self.wk = EnsembleLinear(E, d_model, n_heads * d_head, bias=False)
        for e, seed in enumerate(seeds):
            gen = member_generator(seed + SCOUT_SEED_OFFSET)
            for lin in (self.wq, self.wk):
                normal_(lin.weight[e], d_model**-0.5, gen)

    def forward(self, qin: torch.Tensor, kin: torch.Tensor) -> torch.Tensor:
        """Predicted advantages (B, H, Q, T) from the read's query and key
        features, detached so the scout trains only itself."""
        B, Q, _ = qin.shape
        T = kin.shape[1]
        H, dh = self.n_heads, self.d_head
        q = self.wq(qin.detach()).view(B, Q, H, dh).transpose(1, 2)
        k = self.wk(kin.detach()).view(B, T, H, dh).transpose(1, 2)
        return q @ k.transpose(-1, -2) / dh**0.5


def row_centred(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """x minus its mean over the row's keys (``valid`` keys only, if given)."""
    if valid is None:
        return x - x.mean(-1, keepdim=True)
    w = valid.to(x.dtype)
    mean = (x * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp_min(1)
    return (x - mean) * w


def scout_loss(
    prediction: torch.Tensor, advantage: torch.Tensor, valid: torch.Tensor | None = None, members: int = 1
) -> torch.Tensor:
    """Least squares on row-centred advantages, every key weighted alike, per
    member, (E,): sum it for the ensemble's loss.

    ``A_j`` is defined up to a per-row constant (the read's baseline), so only
    differences between keys are fitted. ``advantage`` is a target: detached.
    """
    err = by_member(row_centred(prediction, valid) - row_centred(advantage.detach(), valid), members).flatten(1)
    if valid is None:
        return err.square().mean(1)
    w = by_member(valid, members).flatten(1).to(err.dtype)
    return err.square().sum(1) / w.sum(1).clamp_min(1)
