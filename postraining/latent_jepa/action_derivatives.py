"""Exact per-sample derivatives of a latent rollout's return with respect to
its actions' standardized noise (CUDA): d_t = dG/d eps_t, G = E[R | z] of
the answer latents, the total derivative through every later mu and sigma
with the recorded noise held. By Stein's lemma E[d_t | s_t] = E[G eps_t |
s_t] = u*_t, the action part every eps-linear Q targets. The probe
(``q_credit_probe``) measures with it; the critic's ``stein`` target
(``q_target``) regresses u on it."""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import Tensor

from .marginal import expected_exact_match
from .text import think_columns

# The replayed rollout must reproduce the free run before its derivatives are
# read (``action_derivatives``' check). The action fixed point's residual is
# in the noise's units, |f(z) - z| / sigma: a misaligned or stale replay is
# off by O(1) there, while the teacher-forced pass's fp32 drift from the
# KV-cached rollout is ~4e-4 (MLQ 15426's worst over 32 batches), so 1e-2
# catches the first with a margin a long run's moving actor keeps. The return
# at the replay's own actions moves by d . (f(z) - z), first order in that
# residual (G's within-group spread is ~5e-2). The adjoint converges exactly.
REPLAY_TOLERANCE = {"replay_residual_eps": 1e-2, "replay_return_err": 1e-3, "adjoint_change": 1e-6}


def replay(ro, z: Tensor):
    """``ro`` with its actions (``Rollout.actions``' order) replaced by z
    (B, K + A, k), differentiably: the thoughts into the prompt latents'
    think columns, the rest as the completion latents."""
    if not ro.think:
        return dataclasses.replace(ro, latents=z)
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    prompt = torch.cat([ro.prompt_latents[:, :cols.start], z[:, :ro.think], ro.prompt_latents[:, cols.stop:]], 1)
    return dataclasses.replace(ro, prompt_latents=prompt, latents=z[:, ro.think:])


def causal_adjoint(direct: Tensor, vjp, steps: int) -> tuple[Tensor, float]:
    """The total derivative lam = dG/dz of G along z = f(z) + noise, f
    strictly causal: the fixed point of lam = direct + J_f^T lam (``vjp``),
    reached exactly within the sequence length (J_f is nilpotent). Returns
    lam and the last iteration's largest change relative to max |lam|, 0
    once ``steps`` exceeds the length (up to the vjp's float repeatability)."""
    lam, change = direct, math.inf
    for _ in range(steps):
        new = direct + vjp(lam)
        scale = float(new.abs().max())
        change, lam = float((new - lam).abs().max()) / scale if scale > 0 else 0.0, new
    return lam, change


def action_derivatives(actor, std_head, decoder, ro, lattice) -> tuple[Tensor, dict]:
    """(B, K + A, k) d = dG/d eps of every valid action of ``ro`` (0 at the
    invalid ones), G = E[R | z] of the replayed answer latents: sigma times
    the causal adjoint of z = mu(z_<t) + sigma(z_<t) eps, the recorded
    noise held. Also the replay's consistency: its largest |f(z) - z| / sigma
    (the teacher-forced pass reproducing the free run's actions, in the
    noise's units), |G(f(z)) -
    ro.rewards| (the return at the replay's own actions), and the adjoint's
    last relative change."""
    from .rl import latent_policy

    actions, _, eps, valid = ro.actions()
    z = actions.detach().clone().requires_grad_(True)
    rz = replay(ro, z)
    mu, std = latent_policy(actor, std_head, rz)
    f = mu + std * eps.float()
    g = expected_exact_match(decoder(rz.latents).float().log_softmax(-1), ro.valid, lattice)
    mask = valid[..., None].float()
    direct = torch.autograd.grad(g.sum(), z, retain_graph=True)[0] * mask
    lam, change = causal_adjoint(
        direct, lambda x: torch.autograd.grad(f, z, x * mask, retain_graph=True)[0] * mask, z.shape[1] + 1)
    with torch.no_grad():
        refit = replay(ro, torch.where(valid[..., None], f.detach(), actions))
        g_f = expected_exact_match(decoder(refit.latents).float().log_softmax(-1), ro.valid, lattice)
    check = {"replay_residual_eps": float(((f.detach() - z.detach()).abs() / std.detach() * mask).max()),
             "replay_return_err": float((g_f - ro.rewards).abs().max()), "adjoint_change": change}
    return (std.detach() * lam).detach(), check


def check_replay(check: dict, where: str) -> None:
    """Fail closed when ``action_derivatives``' consistency ``check`` exceeds
    ``REPLAY_TOLERANCE``: the derivatives would not be the rollout's."""
    failed = {key: check[key] for key, tol in REPLAY_TOLERANCE.items() if not check[key] <= tol}
    if failed:
        raise SystemExit(f"{where}: the replay does not reproduce the rollout {failed}")
