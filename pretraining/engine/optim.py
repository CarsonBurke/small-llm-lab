"""Muon on matrices, AdamW on everything gathered or scalar, and the schedule.

Recipe (from the matched token reference `nanogpt_latest_mathglm_v6_matched_2k_v7`):
Muon 0.025 (per-head for Q/K/V, wd 0.05, momentum 0.85 -> 0.95 over 500 steps)
on block matrices; AdamW (0.8, 0.95), wd 0.001 with lookup 0.7, head 0.004,
conv 0.004, scalars 0.015; cosine schedule with 1% warmup.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from pretraining.engine.layers import CausalSelfAttention, KimiDeltaAttention, LocalAttention


def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if transposed else X


@torch.compile
def muon_update(grad: Tensor, momentum: Tensor, mu: Tensor) -> Tensor:
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu)
    update = zeropower_via_newtonschulz5(update)
    return update * max(1, grad.size(-2) / grad.size(-1)) ** 0.5


class Muon(torch.optim.Optimizer):
    """Single-process Muon; ``heads`` > 1 orthogonalizes each head's rows.

    ``groups`` are ``(params_with_heads, lr)`` pairs, so a family can give its
    stages their own learning rates."""

    def __init__(self, groups: Iterable[tuple], weight_decay: float, mu: float):
        self.heads: dict[int, int] = {}
        param_groups = []
        for entry in groups:
            if len(entry) == 2:
                params_with_heads, lr = entry
                wd = weight_decay
            else:
                params_with_heads, lr, wd = entry
            self.heads |= {id(p): h for p, h in params_with_heads}
            params = sorted((p for p, _ in params_with_heads), key=lambda p: p.size(), reverse=True)
            param_groups.append(dict(params=params, lr=lr, weight_decay=wd))
        super().__init__(param_groups, dict(weight_decay=weight_decay, mu=mu))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                    state["mu"] = torch.empty((), device=p.device)
                state["mu"].fill_(group["mu"])
                heads = self.heads[id(p)]
                shape = (heads, p.size(0) // heads, p.size(1))
                update = muon_update(p.grad.view(shape), state["momentum"].view(shape), state["mu"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape_as(p), alpha=-group["lr"])


@dataclass(frozen=True)
class OptimizerConfig:
    embed_lr: float = 0.7
    head_lr: float = 0.004
    scalar_lr: float = 0.015
    conv_lr: float = 0.004
    muon_lr: float = 0.025
    adam_wd: float = 0.001
    muon_wd: float = 0.05


def build_optimizers(
    model: nn.Module,
    lookup: list[nn.Parameter],
    head: list[nn.Parameter],
    config: OptimizerConfig,
    lr_scale: Callable[[str], float] | None = None,
) -> list[torch.optim.Optimizer]:
    """Partition ``model``'s parameters: the family names its lookup tables
    and direct-output matrices; shared blocks and remaining matrices and
    scalars are classified here. ``lr_scale`` maps a parameter name to a
    multiplier of its group's learning rate (a family's stage rule)."""
    decay, conv, per_head = [], [], []
    for module in model.modules():
        if isinstance(module, KimiDeltaAttention):
            decay += [module.A_log, module.dt_bias]
            conv += [c.weight for c in (module.q_conv1d, module.k_conv1d, module.v_conv1d)]
            per_head += [(l.weight, module.num_heads) for l in (module.q_proj, module.k_proj, module.v_proj)]
        elif isinstance(module, (CausalSelfAttention, LocalAttention)):
            per_head += [(l.weight, module.num_heads) for l in (module.q, module.k, module.v)]
    heads = {id(p): h for p, h in per_head}
    extra_adam_specs: list[dict] = []
    extra_muon_nd: list[tuple[nn.Parameter, int]] = []
    if hasattr(model, "optimizer_overrides"):
        extra_adam_specs, extra_muon_nd = model.optimizer_overrides()
    extra_ids = {id(p) for g in extra_adam_specs for p in g["params"]} | {id(p) for p, _ in extra_muon_nd}
    special = {id(p) for p in lookup + head + decay + conv} | set(heads) | extra_ids
    scales = {id(p): lr_scale(name) if lr_scale else 1.0 for name, p in model.named_parameters()}

    def scaled(params: list[nn.Parameter], lr: float, **options) -> list[dict]:
        by_scale: dict[float, list[nn.Parameter]] = {}
        for p in params:
            if id(p) in extra_ids:
                continue
            by_scale.setdefault(scales[id(p)], []).append(p)
        return [dict(params=ps, lr=lr * scale, **options) for scale, ps in sorted(by_scale.items())]

    extra_adam_groups: list[dict] = []
    for spec in extra_adam_specs:
        opts = {k: v for k, v in spec.items() if k not in ("params", "lr")}
        by_scale_spec: dict[float, list[nn.Parameter]] = {}
        for p in spec["params"]:
            by_scale_spec.setdefault(scales[id(p)], []).append(p)
        for scale, ps in sorted(by_scale_spec.items()):
            extra_adam_groups.append(dict(params=ps, lr=spec["lr"] * scale, **opts))

    scalars = [p for p in model.parameters() if p.ndim < 2 and id(p) not in special]
    matrices = [p for p in model.parameters() if p.ndim == 2 and id(p) not in special]
    adam = torch.optim.AdamW(
        [
            *scaled(lookup, config.embed_lr),
            *scaled(head, config.head_lr),
            *scaled(scalars, config.scalar_lr),
            *scaled(conv, config.conv_lr),
            *scaled(decay, config.scalar_lr, weight_decay=0.0),
            *extra_adam_groups,
        ],
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=config.adam_wd,
        fused=True,
    )
    by_scale: dict[float, list[tuple[Tensor, int]]] = {}
    for p, h in [(p, 1) for p in matrices] + [(p, h) for p, h in per_head if id(p) not in extra_ids]:
        by_scale.setdefault(scales[id(p)], []).append((p, h))
    muon_groups: list[tuple] = [
        (params, config.muon_lr * scale) for scale, params in sorted(by_scale.items())
    ]
    if extra_muon_nd:
        by_scale_nd: dict[float, list[tuple[Tensor, int]]] = {}
        for p, h in extra_muon_nd:
            by_scale_nd.setdefault(scales[id(p)], []).append((p, h))
        muon_groups.extend(
            (params, config.muon_lr * scale, 0.0) for scale, params in sorted(by_scale_nd.items())
        )
    muon = Muon(
        muon_groups,
        weight_decay=config.muon_wd,
        mu=0.85,
    )
    owned = [p for opt in (adam, muon) for g in opt.param_groups for p in g["params"]]
    if len(owned) != len({id(p) for p in owned}) or {id(p) for p in owned} != {id(p) for p in model.parameters()}:
        raise RuntimeError("every parameter must belong to exactly one optimizer group")
    for opt in (adam, muon):
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return [adam, muon]


def set_schedule(optimizers, step: int, schedule_steps: int, warmup_fraction=0.01, momentum_warmup=500):
    warmup = max(1, round(schedule_steps * warmup_fraction))
    if step < warmup:
        eta = (step + 1) / warmup
    else:
        eta = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (schedule_steps - warmup)))
    mu = 0.85 + min(step / momentum_warmup, 1.0) * (0.95 - 0.85)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
            if "mu" in group:
                group["mu"] = mu
    return eta
