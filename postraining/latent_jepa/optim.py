"""Optimizers for the latent JEPA stages: Polar Express NorMuon on hidden
matrices, AdamW on everything else.

NorMuon (arXiv 2510.05491) is Muon with a per-lane second moment applied
after orthogonalization, rescaled to keep the orthogonalized update's
Frobenius norm, so every neuron moves at a balanced rate without losing
Muon's conditioning. Lanes follow modded-nanogpt's NorMuon
(records/track_1_short/2025-12-11_NorMuonOptimsAndFixes): the statistic is a
mean over the shorter dimension, one lane per entry of the longer one, so an
MLP's hidden neurons are the lanes of both its input (tall) and output (wide)
matrix. Orthogonalization is Polar Express (arXiv 2505.16932) with the five
per-iteration coefficients and matched 2e-2 safety factor from
``postraining.muon``. Rectangular matrices take the usual
``max(1, rows / cols) ** 0.5`` lr scale, and weight decay is cautious (arXiv
2510.12402) exactly as modded-nanogpt applies it: only entries whose update
points the same way as the weight decay, at ``weight_decay * lr * lr_eff``
per step (their ``eff_wd`` times their ``eff_lr``).

Same-shaped matrices are stepped as one stack through a single compiled
function; the state (Nesterov momentum and the per-lane second moment) lives
in ``self.state`` per parameter, so ``state_dict`` round-trips exactly.

Embeddings, positional tables, vector parameters (norms, biases, BatchNorm)
and the network's input and output layers stay on AdamW: orthogonalizing a
lookup table, a logit head or a regression head is not what Muon's geometry
is for.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..muon import polar_express_coeffs

SCHEMA = "polar_express5_normuon_longer_lanes_nesterov_rect_sqrt_cautious_wd/v2"


def _lane_dim(rows: int, cols: int) -> int:
    """The dimension the lane statistic averages over: the shorter one."""
    return -1 if rows >= cols else -2


def _normuon_update(params: Tensor, grads: Tensor, momenta: Tensor, second: Tensor, momentum: Tensor,
                    beta2: Tensor, lr: Tensor, weight_decay: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(S, rows, cols) stacks -> (params', momenta', second'). The scalars are
    0-D tensors so schedules never recompile."""
    momenta = momenta.lerp(grads, 1 - momentum)
    g = grads.lerp(momenta, momentum)  # Nesterov
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * (1 + 2e-2) + 1e-6)
    for a, b, c in polar_express_coeffs:
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if tall:
        x = x.mT
    u = x.float()
    dim = _lane_dim(u.size(-2), u.size(-1))
    lane = u.square().mean(dim, keepdim=True)
    second = second.lerp(lane, 1 - beta2)
    scaled = u * second.clamp_min(1e-10).rsqrt()
    scaled = scaled * (u.square().sum((-2, -1), keepdim=True).sqrt()
                       / scaled.square().sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-10))
    rect = max(1.0, u.size(-2) / u.size(-1)) ** 0.5
    # modded-nanogpt's cautious step: p - mask * (wd * lr) * lr_eff * p - lr_eff * u with
    # lr_eff = lr * rect, i.e. the decay rate is weight_decay * lr * lr_eff per step.
    mask = (scaled * params >= 0).float()
    lr_eff = lr * rect
    params = params - lr_eff * (mask * weight_decay * lr * params + scaled)
    return params, momenta, second


_compiled = torch.compile(_normuon_update, dynamic=False, fullgraph=True) if torch.cuda.is_available() \
    else _normuon_update


class NorMuon(torch.optim.Optimizer):
    """Every parameter must be a matrix and carry a grad each step (the
    pretraining losses touch every weight). ``splits`` maps a fused parameter
    to its count of equal row blocks (a fused QKV projection is three
    matrices): each block is orthogonalized as its own matrix, so the
    optimizer geometry matches separate projections."""

    def __init__(self, params, lr: float, momentum: float = 0.95, beta2: float = 0.95, weight_decay: float = 0.0,
                 splits: dict[Tensor, int] | None = None):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=weight_decay))
        owned = {id(p) for group in self.param_groups for p in group["params"]}
        self._splits = {}
        for p, k in (splits or {}).items():
            if id(p) not in owned or p.size(0) % k:
                raise ValueError("a split must name an owned parameter and divide its rows")
            self._splits[id(p)] = k
        for group in self.param_groups:
            if any(p.ndim != 2 for p in group["params"]):
                raise ValueError("NorMuon steps matrices only")
        self._scalars = tuple(torch.zeros((), device="cpu") for _ in range(4))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for scalar, key in zip(self._scalars, ("momentum", "beta2", "lr", "weight_decay")):
                scalar.fill_(group[key])
            # Bucket the logical matrices (row blocks) by shape.
            shapes: dict[tuple, list[tuple[Tensor, int]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    raise RuntimeError("NorMuon parameter has no gradient")
                k = self._splits.get(id(p), 1)
                rows, cols = p.size(0) // k, p.size(1)
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                    lanes = (k, rows, 1) if _lane_dim(rows, cols) == -1 else (k, 1, cols)
                    state["second"] = torch.zeros(lanes, device=p.device, dtype=torch.float32)
                shapes.setdefault((rows, cols), []).append((p, k))
            for (rows, cols), members in shapes.items():
                def blocks(get):
                    return torch.cat([get(p).reshape(k, rows, -1) for p, k in members])
                params = [p for p, _ in members]
                counts = [k for _, k in members]
                updated, momenta, second = _compiled(
                    blocks(lambda p: p.float()), blocks(lambda p: p.grad.float()),
                    blocks(lambda p: self.state[p]["momentum"]),
                    torch.cat([self.state[p]["second"] for p in params]), *self._scalars)
                torch._foreach_copy_([self.state[p]["momentum"] for p in params],
                                     [m.reshape(p.shape) for m, p in zip(momenta.split(counts), params)])
                torch._foreach_copy_([self.state[p]["second"] for p in params], list(second.split(counts)))
                torch._foreach_copy_(params, [w.reshape(p.shape) for w, p in zip(updated.split(counts), params)])


def split_parameters(model: nn.Module, interface: tuple[nn.Module, ...] = ()) -> tuple[list, dict, list]:
    """(matrices, splits, rest): weights of every ``nn.Linear`` except the
    ``interface`` (input and output) layers go to NorMuon, with each
    attention block's fused QKV split into its three projections;
    embeddings, positional tables, vectors and the interface go to AdamW."""
    from .model import Block

    excluded = {id(m.weight) for m in interface}
    matrices = [m.weight for m in model.modules() if isinstance(m, nn.Linear) and id(m.weight) not in excluded]
    splits = {m.qkv.weight: 3 for m in model.modules() if isinstance(m, Block)}
    chosen = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    return matrices, splits, rest
