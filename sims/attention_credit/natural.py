"""Attention-Fisher natural gradient for the score parameters W_q, W_k.

Softmax multiplies every key's advantage by its weight: the exact score
gradient is a_j A_j. Every step computes A_j for every key, and a confident
head throws almost all of it away, so confidence blocks revision. The
attention-Fisher natural gradient measures a parameter step by how far it
moves the attention distributions (their KL), not by its Euclidean length.
Raising a key that holds 1e-5 of the mass barely moves the distribution, so
in that geometry it is cheap, and the step reaches it at full strength.

Per query row the score-space Fisher is ``diag(a) - a a^T``. For head h's key
projection, ds_ij = q_i . (W_k x_j) / sqrt(d_h), so with K-FAC's independence
approximation the Fisher of W_k is

    F_k = E_i[q_i q_i^T] / d_h  (x)  E_i[Cov_{a_i}(x)]

and, symmetrically, F_q = E_i[Cov_{a_i}(k)] / d_h (x) E_i[x_i x_i^T] for W_q.
The step is F^-1 g = L^-1 G R^-1 for each head's (d_h x d) block.

In a saturated row, Cov_a(x) is the buried keys' spread around the
incumbent, weighted by their tiny masses, while the gradient is the same
masses times their advantages. The masses cancel: the W_k step regresses
advantage on key features over the buried keys, summed over rows before
inverting. Evidence that is consistent across rows accumulates at a rate set
by its consistency, not by how confident the head is. The preconditioner is
positive definite, so the fixed points are the loss's. Nothing is added to
the update, which is what keeps the belief unbiased.

The factors are expectations over rows, kept as an EMA per member and head.
The preconditioned gradient replaces the exact one before the optimizer's
step, and the optimizer still chooses the step size: Adam's per-element
normalisation removes any overall scale, so what the preconditioner
contributes is its anisotropy. Damping is relative to each factor's mean
eigenvalue, which bounds its condition number at about 1/damping.
"""

from __future__ import annotations

import torch

from .ensemble import by_member
from .model import CreditSim, Forward


def attended_cov(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """sum over rows of Cov_{a_i}(x), per member and head.

    a: (E, b, H, Q, T) attention rows; x: (E, b, T, n) shared by the heads,
    or (E, b, H, T, n) per head. Returns (E, H, n, n) summed over (b, Q).
    """
    if x.dim() == 4:
        x = x[:, :, None].expand(-1, -1, a.shape[2], -1, -1)
    mass = a.sum(3)  # (E, b, H, T): sum_i a_ij, since x_j does not depend on the row
    second = torch.einsum("ebht,ebhtn,ebhtm->ehnm", mass, x, x)
    mean = a @ x  # (E, b, H, Q, n)
    return second - torch.einsum("ebhqn,ebhqm->ehnm", mean, mean)


class AttentionFisher:
    def __init__(self, model: CreditSim, beta: float = 0.95, damping: float = 1e-3):
        if model.cfg.qk_norm or model.head_gate is not None:
            raise ValueError("the attention-Fisher factors assume plain scores")
        self.model, self.beta, self.damping = model, beta, damping
        self.factors: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def observe(self, fwd: Forward) -> None:
        """Fold this batch's factors into the EMA."""
        E = self.model.members
        a = by_member(fwd.attn.detach(), E)  # (E, b, H, Q, T)
        rows = a.shape[1] * a.shape[3]
        q = by_member(fwd.q.detach(), E)  # (E, b, H, Q, dh)
        k = by_member(fwd.k.detach(), E)  # (E, b, H, T, dh)
        dh = q.shape[-1]
        new = {
            "k_left": torch.einsum("ebhqn,ebhqm->ehnm", q, q) / (rows * dh),
            "k_right": attended_cov(a, by_member(fwd.kin.detach(), E)) / rows,
            "q_left": attended_cov(a, k) / (rows * dh),
        }
        xq = by_member(fwd.qin.detach(), E)  # (E, b, Q, d)
        new["q_right"] = torch.einsum("ebqn,ebqm->enm", xq, xq)[:, None].expand(-1, a.shape[2], -1, -1) / rows
        for name, value in new.items():
            old = self.factors.get(name)
            self.factors[name] = value if old is None else old.lerp(value, 1 - self.beta)

    def inverse(self, f: torch.Tensor) -> torch.Tensor:
        n = f.shape[-1]
        lam = self.damping * f.diagonal(dim1=-2, dim2=-1).mean(-1)
        eye = torch.eye(n, dtype=f.dtype, device=f.device)
        return torch.linalg.inv(f + lam[..., None, None] * eye)

    @torch.no_grad()
    def precondition(self) -> None:
        """Replace W_q's and W_k's gradients with L^-1 G R^-1 per member and head."""
        m = self.model
        E, H, dh = m.members, m.cfg.n_heads, m.cfg.d_head
        for lin, side in ((m.wk, "k"), (m.wq, "q")):
            g = lin.weight.grad
            if g is None:
                continue
            blocks = g.reshape(E, H, dh, -1)
            out = self.inverse(self.factors[f"{side}_left"]) @ blocks @ self.inverse(self.factors[f"{side}_right"])
            g.copy_(out.reshape(g.shape))
