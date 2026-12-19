"""Optimizers for the sim: AdamW everywhere, or modded-nanogpt's split.

modded-nanogpt (track_1_short/training.py) steps its projection matrices with
ANVIL, a Muon descendant: momentum, then a polynomial cascade that drives every
singular value of the update toward 1. Embeddings, the unembedding and scalars
stay on Adam. ``EnsembleMuon`` keeps that split and the core of the update
(Nesterov momentum and a quintic polar cascade, ANVIL's six maps) and leaves out
the twin-rail momentum, which tunes a long schedule the sim does not have.

Step size. An orthogonal update of an n x m matrix has entry RMS
1 / sqrt(max(n, m)); it is scaled by 0.2 * sqrt(max(n, m)) to the RMS of a
typical Adam step (Moonlight's convention), so one ``lr`` serves both optimizers
and an arm's comparison with AdamW changes the update's direction, not its size.
"""

from __future__ import annotations

import torch

from .model import CreditSim

# ANVIL_MAPS (modded-nanogpt track_1_short/optim/anvil.py): six quintic maps
# X <- a X + (b A + c A^2) X with A = X X^T, applied after dividing X by
# 1.05 ||X||_F so every singular value starts below 1.
POLAR_MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)


def polar(x: torch.Tensor) -> torch.Tensor:
    """Approximate orthogonal polar factor of each matrix in a (..., n, m) stack."""
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (1.05 * x.flatten(-2).norm(dim=-1)[..., None, None] + 1e-6)
    for a, b, c in POLAR_MAPS:
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


class EnsembleMuon(torch.optim.Optimizer):
    """Muon for ensemble matrices (E, out, in): each member's matrix gets its
    own orthogonalised update."""

    def __init__(self, params, lr: float, momentum: float = 0.95, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dim() != 3:
                    raise ValueError(f"EnsembleMuon steps (E, out, in) matrices, got {tuple(p.shape)}")
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                buf = state["momentum"]
                buf.lerp_(p.grad, 1 - mu)
                update = polar(p.grad.lerp(buf, mu))  # Nesterov
                # A member whose gradient is all zero (dead, or masked) has a zero update.
                update = update * p.grad.flatten(1).any(1).view(-1, 1, 1)
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr * 0.2 * max(p.shape[-2:]) ** 0.5)


class Optimizers:
    """Several optimizers stepped as one; ``param_groups`` spans all of them."""

    def __init__(self, *opts: torch.optim.Optimizer):
        self.opts = opts

    @property
    def param_groups(self) -> list[dict]:
        return [g for opt in self.opts for g in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.opts:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.opts:
            opt.step()

    def momentum(self, p: torch.Tensor) -> torch.Tensor:
        """The exact gradient's first moment for ``p``, whichever optimizer owns it."""
        for opt in self.opts:
            if p in opt.state:
                state = opt.state[p]
                return state["exp_avg"] if "exp_avg" in state else state["momentum"]
        raise KeyError("parameter has no optimizer state yet")


def muon_matrices(model: CreditSim) -> list[torch.nn.Parameter]:
    """The hidden projection matrices modded-nanogpt steps with ANVIL: attention
    (q, k, v, o) and the readout MLP. Embeddings, the unembedding, norms, biases
    and gates stay on Adam."""
    mods = [model.wq, model.wk, model.wv, model.wo]
    if model.mlp is not None:
        mods += [model.mlp[1], model.mlp[3]]
    return [m.weight for m in mods if m.weight.requires_grad]


def build_optimizer(model: CreditSim, kind: str, lr: float, weight_decay: float, momentum: float | None = None) -> Optimizers:
    """``momentum`` is the first-moment decay of the optimizer that steps the
    hidden matrices: Adam's beta1 (every parameter) or Muon's momentum (the
    matrices; AdamW on the rest keeps 0.9). None is the default, 0.9 or 0.95."""
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "adamw":
        beta1 = 0.9 if momentum is None else momentum
        return Optimizers(torch.optim.AdamW(params, lr=lr, betas=(beta1, 0.95), weight_decay=weight_decay))
    if kind == "muon":
        matrices = muon_matrices(model)
        ids = {id(p) for p in matrices}
        rest = [p for p in params if id(p) not in ids]
        return Optimizers(
            EnsembleMuon(matrices, lr=lr, momentum=0.95 if momentum is None else momentum, weight_decay=weight_decay),
            torch.optim.AdamW(rest, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay),
        )
    raise ValueError(f"unknown optimizer {kind!r}")
