"""The optimizer's own response to an estimator, at frozen weights: NorMuon walks shadow copies of the matrices on
one half of a probe's batches, and the displacement is scored against independent gradient estimates from the other
half. Gradient norms and SNR do not say this, since NorMuon normalizes per lane and accumulates momentum."""

from __future__ import annotations

import torch

from .optim import NorMuon


class StepWalk:
    def __init__(self, matrices: list[torch.Tensor], splits: dict, lr: float, weight_decay: float):
        self.start = matrices
        self.shadow = [torch.nn.Parameter(p.detach().clone()) for p in matrices]
        by_id = {id(p): s for p, s in zip(matrices, self.shadow)}
        self.opt = NorMuon(self.shadow, lr=lr, weight_decay=weight_decay,
                           splits={by_id[id(p)]: k for p, k in splits.items() if id(p) in by_id})
        self.lr, self.steps = lr, 0

    def ascend(self, grads: list[torch.Tensor]) -> None:
        """One step up ``grads``, aligned with ``matrices``."""
        for s, g in zip(self.shadow, grads):
            s.grad = -g.detach().float()
        self.opt.step()
        self.steps += 1

    def displacement(self) -> list[torch.Tensor]:
        return [s.detach() - p.detach() for s, p in zip(self.shadow, self.start)]


def walk_report(delta: list[torch.Tensor], modules: dict[str, list[int]], reference: torch.Tensor, offsets: list[slice],
                lr: float, steps: int) -> dict[str, dict]:
    """Per module: |delta|, its share of the coherent bound lr t sqrt(min dim) summed over matrices, and delta . g
    with its standard error, ``reference`` (blocks, parameters) independent of the walk."""
    out = {}
    for name, members in modules.items():
        flat = torch.cat([delta[i].flatten() for i in members])
        ref = torch.cat([reference[:, offsets[i]] for i in members], 1).float()
        dots = ref @ flat
        bound = sum(lr * steps * min(delta[i].shape) ** 0.5 for i in members)
        out[name] = {"norm": float(flat.norm()), "coherent_share": float(flat.norm()) / bound,
                     "dot": float(dots.mean()), "dot_se": float(dots.std() / len(dots) ** 0.5) if len(dots) > 1 else float("nan")}
    return out
