"""Level-set guard: a credit rule's departure from the exact gradient may move
the weights only along directions the loss is indifferent to, to first order.

Why. A posterior rule's update is ``exact + x``. Sent to one optimizer, the
departure ``x`` is a persistent, non-zero-mean term under the data whenever the
model's predictive is miscalibrated (it is zero-mean only under the model's own
predictive), and Adam moves a consistent term at the full coherent rate. From
scratch that bias sharpens every head; with ``credit_orth`` removing the
temperature direction it flattens them instead (NOTES 2026-11-13). Either way
exploration changes what the model believes.

The guard separates the two in the update. The exact gradient goes to the
model's AdamW unchanged. The departure, backpropagated from the scores to the
score parameters on its own, keeps its own Adam moments, and its step is
projected, per head block, orthogonal to the exact gradient's momentum:

    theta <- theta - lr * [ adam(g) + Pi( m_x / sqrt(v_x) ) ]

With the exact gradient in continuous time, dL/dt = -<g, P g> plus the
departure's term, which the projection makes exactly zero: L is a Lyapunov
function, the departure moves theta along level sets, and the fixed points are
L's. Under Muon (``optim.EnsembleMuon``) the reference is Muon's momentum and the
exact step is its polar factor rather than adam(g); the projection still removes
the departure's component along the exact gradient's momentum, which is what the
first-order argument needs when the momentum tracks the gradient. With stochastic momentum the departure can move theta only where the true
gradient is below its own noise. In the user's terms: focus may move because
of uncertainty; belief moves only on evidence.

Blocks. Each head's rows of W_q and W_k are one block per member; the score
norms' gains and biases (shared by the heads) are one block per member. A
finer partition removes more directions (one per block).
"""

from __future__ import annotations

import torch

from .model import CreditSim
from .optim import Optimizers


class LevelSetGuard:
    def __init__(self, model: CreditSim, betas: tuple[float, float], eps: float = 1e-8):
        E, H = model.members, model.cfg.n_heads
        self.params: list[tuple[torch.Tensor, tuple[int, ...]]] = []
        for lin in (model.wq, model.wk):
            self.params.append((lin.weight, (E, H, -1)))  # (E, H * dh, d): each head's dh rows
        for norm in (model.ln_q, model.ln_k):
            for p in (norm.weight, norm.bias):
                self.params.append((p, (E, 1, -1)))
        self.params = [(p, blocks) for p, blocks in self.params if p.requires_grad]
        self.betas, self.eps = betas, eps
        self.m = [torch.zeros_like(p) for p, _ in self.params]
        self.v = [torch.zeros_like(p) for p, _ in self.params]
        self.steps = 0

    def departure_grads(self, scores: torch.Tensor, departure: torch.Tensor) -> list[torch.Tensor]:
        """The departure's gradient on each guarded parameter, backpropagated
        from the scores alone (the forward graph must be retained)."""
        grads = torch.autograd.grad(scores, [p for p, _ in self.params], departure, retain_graph=False, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for (p, _), g in zip(self.params, grads)]

    @torch.no_grad()
    def step(self, grads: list[torch.Tensor], opt: Optimizers, lr: float, alive: torch.Tensor) -> torch.Tensor:
        """Apply the projected departure step after ``opt.step()``; returns, per
        member, the fraction of the step's squared norm the projection removed."""
        b1, b2 = self.betas
        self.steps += 1
        removed = torch.zeros(alive.shape, dtype=self.m[0].dtype, device=self.m[0].device)
        total = torch.zeros_like(removed)
        for (p, blocks), g, m, v in zip(self.params, grads, self.m, self.v):
            g = g.masked_fill(~alive.view(-1, *[1] * (g.dim() - 1)), 0.0)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            u = (m / (1 - b1**self.steps)) / ((v / (1 - b2**self.steps)).sqrt() + self.eps)
            ref = opt.momentum(p).reshape(blocks)
            ub = u.reshape(blocks) * alive.view(-1, 1, 1).to(u.dtype)  # a dead member stays put
            coef = (ub * ref).sum(-1, keepdim=True) / (ref * ref).sum(-1, keepdim=True).clamp_min(1e-30)
            proj = coef * ref
            removed += proj.square().flatten(1).sum(1)
            total += ub.square().flatten(1).sum(1)
            p.sub_((ub - proj).reshape(p.shape), alpha=lr)
        return removed / total.clamp_min(1e-30)
