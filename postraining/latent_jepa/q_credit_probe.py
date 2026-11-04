"""Frozen-checkpoint probe of the q critic as the actor's credit (CUDA; mlq).

The question before any ``--q-credit action_value`` run: does the trained
critic's Q(s_t, a_t) carry the action signal that would replace the row's
return G? On fresh batches of the run's own plan beyond those the checkpoint
consumed (a critic warmup's, then one per iteration: prompts neither the
actor nor the critic has seen), with the
actor, std head, decoder and critic frozen and nothing fitted on the probe's
batches, it measures:

- per-action calibration: action R^2 of Q over c (overall, thinking,
  answer), binned reliability of c and Q against G, the prompt value's
  error against the leave-one-out level;
- the expected gradients of six actor credits over the actor's and the std
  head's parameters, from K independent batches: |E g|^2, SNR, cos(E g_X,
  E g_return) and the first-order ascent E g_X . E g_return / |E g_return|^2,
  each as an unbiased U-statistic (``u_statistics``) with a delete-one-block
  jackknife standard error. ``return`` (MaxRL's N a_i) is unbiased for the
  objective's gradient, as are ``control_variate`` and ``qprop``: their cos
  is 1 in expectation, the probe's own check;
  The K batches' gradients are averaged in ``--blocks`` contiguous blocks
  and the statistics read the block means (independent, each with mean
  E g), so K can resolve E g_return without holding K gradients; a block
  mean's SNR is K / blocks times one batch's, reported as ``snr_batch``;
- the action signal itself (``action_derivatives``, ``stein_signal``): G =
  E[R | z] is a deterministic, differentiable function of the standardized
  noises, so d_t = dG/d eps_t (the total derivative through every later
  mu and sigma, the other noises held) is exact per sample, and by
  Stein's lemma E[d_t | s_t] = u*_t = E[Q^pi(s_t, .) eps_t | s_t], the
  action part every eps-linear Q targets. It checks Stein's identity
  E[(G - b) eps_t] = E[d_t] (an adjoint error fails it), bounds Var(G | s_0)
  by the Gaussian Poincare sum of E|d_t|^2, and at the first thought, whose
  state a prompt's rows share, measures |u*|^2 against Var(G | s_0) (the
  linear action ceiling) and the critic's u against u* exactly. The
  derivative is a measurement: neither the critic's target nor the
  actor's estimator uses it;
- the head's capacity: on the frozen critic's states h and the actor's
  detached (mu, log sigma) context x = [h, mu, log sigma], Q heads c + u .
  eps and c + u . eps + v . (eps^2 - 1) / 2 (Hermite: E_pi Q = c exactly),
  linear in h or in x, and an MLP on [x, eps], each against its own
  state-only V; and u heads fit to d itself. All are refit to convergence on
  prompts disjoint from the held-out ones. A head that cannot reach positive
  held-out action R^2 on these features shows the data, not the head's
  width or inputs, limits the action signal.

The credits, per action t of row i, with w = N c_i and m = m_i MaxRL's
(``maxrl.py``), sigma the behavior std and eps its standardized noise:

  return            w (G - m)                       Algorithm 1
  action_value      w (Q_t - m)                     --q-credit action_value
  action_advantage  w (Q_t - c_t) = w u_t . eps_t   its zero-mean part removed
  control_variate   w (G - b_t)                     the default recipe's
  qprop             w (G - Q_t), plus w (u_t / sigma_t) . grad mu_t
                    (Stein's lemma: E_a[Q grad log pi] for Q affine in eps;
                    unbiased for any u)
  value_td          w (c_{t+1} - c_t), c after the last action := G
                    (transitions are deterministic: Q^pi(s_t, a_t) = V^pi(s_{t+1}))
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import policy as P
from .env import TextEnv, load_pretrained
from .gate import load_grader
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .runs import load_parent, sha256_file
from .sft_onepass import make_plan
from .action_derivatives import REPLAY_TOLERANCE, action_derivatives, check_replay, replay

SCHEMA = "q_credit_probe/v2"
CREDITS = ("return", "action_value", "action_advantage", "control_variate", "qprop", "value_td")
UNBIASED = ("return", "control_variate", "qprop")
# Rollout seeds of their own: no training iteration's stream.
PROBE_SEED_DOMAIN = 3 << 60
# A Stein-check column's t^2 has mean nu / (nu - 2) for nu = n - 1: columns
# with fewer rows (long answers' tails, the widest batch's padding) are left out.
STEIN_MIN_ROWS = 30
CRITIC_SCHEMA = "copied_actor_backbone_linear_q/v1"


def next_values(c: Tensor, valid: Tensor, returns: Tensor) -> Tensor:
    """(B, W) the critic's value after each action: c_{t+1} at the next
    valid column, the row's return ``returns`` (B,) after its last valid
    action (deterministic transitions: the final state's value is G)."""
    after = torch.cat([c[:, 1:], c.new_zeros(c.shape[0], 1)], 1)
    nxt = torch.cat([valid[:, 1:], valid.new_zeros(valid.shape[0], 1)], 1)
    last = valid & ~nxt
    return torch.where(last, returns.float()[:, None], after)


def credit_coefficients(returns: Tensor, level: Tensor, weight: Tensor, c: Tensor, q: Tensor, valid: Tensor,
                        cv: Tensor) -> dict[str, Tensor]:
    """(B, W) score coefficients of each credit (module docstring); ``cv``
    the control variate's w (G - b_t) as ``rl`` computes it. ``qprop``'s
    is its score part; its analytic part is ``qprop_analytic``'s."""
    w, g, m = weight.float()[:, None], returns.float()[:, None], level.float()[:, None]
    c, q = c.float(), q.float()
    return {"return": (w * (g - m)).expand_as(c), "action_value": w * (q - m), "action_advantage": w * (q - c),
            "control_variate": cv.float(), "qprop": w * (g - q),
            "value_td": w * (next_values(c, valid, returns) - c)}


def qprop_analytic(weight: Tensor, u: Tensor, sigma: Tensor, mu: Tensor) -> Tensor:
    """(B, W) the surrogate whose gradient is w (u / sigma) . grad mu, the
    exact E_a[Q grad log pi] of Q = c + u . eps, eps = (z - mu) / sigma, at
    the behavior policy (u and sigma detached)."""
    return (weight.float()[:, None, None] * (u / sigma).detach() * mu).sum(-1)


def shared_first_state(u: Tensor, group: int) -> Tensor:
    """(prompts, k) the critic's first-thought u, which a group's rows share
    (their state is the prompt alone); raises if they read different ones."""
    u0 = u[:, 0].view(-1, group, u.shape[-1])
    if not torch.allclose(u0, u0[:, :1].expand_as(u0), atol=1e-4, rtol=1e-3):
        raise ValueError("a group's rows read different first-thought critic states")
    return u0[:, 0]


def pad_columns(tensors: list[Tensor], value=0) -> Tensor:
    """Concatenate per-batch (B, W_b, ...) tensors along the rows, each
    right-padded to the widest W_b with ``value`` (invalid columns)."""
    width = max(t.shape[1] for t in tensors)
    return torch.cat([F.pad(t, (0, 0) * (t.dim() - 2) + (0, width - t.shape[1]), value=value)
                      if t.shape[1] < width else t for t in tensors])


def stein_signal(d: Tensor, u: Tensor, eps: Tensor, g: Tensor, c: Tensor, valid: Tensor, think: Tensor,
                 group: int) -> dict:
    """The action signal's measurements from per-sample derivatives d =
    dG/d eps (``action_derivatives``) and the critic's (c, u), rows
    prompt-major, ``group`` per prompt, sharing the first thought's state:

    - ``stein_check``: per action column, the mean of (G - b) eps_t - d_t
      over the valid rows (b the row's leave-one-out group mean, independent
      of its eps), 0 in expectation; over the columns with at least
      ``STEIN_MIN_ROWS`` valid rows, its mean squared z-score is ~1 when d
      is the derivative, and ``mean_z2_zero_d`` is the same with d = 0 (the
      check's power: near 1 when E[d_t] ~ 0, where it cannot tell). The
      powered check is at the first thought: with phi_i the leave-one-out
      group mean of d_0 (a function of the other rows only), each term of
      sum (G - b) eps_0 . phi matches sum d_0 . phi's in expectation, so
      their ratio, the slope, is 1 for the true derivative up to an O(1 /
      prompts) ratio bias, with a delete-one-prompt jackknife SE (its power
      scales with sum |u*|^2: little where the linear ceiling is ~0);
    - ``poincare``: the mean Var(G | s_0) (a group's unbiased variance) and
      the mean sum_t E|d_t|^2 that bounds it;
    - ``first_thought``: over prompts, the unbiased |u*|^2 (the off-diagonal
      pairs of the group's d_0), |u|^2 and u . u*, the linear ceiling
      |u*|^2 / Var(G | s_0), the critic's expected action gain (2 u . u* -
      |u|^2) / Var(G | s_0) (MSE(c) - MSE(c + u . eps) in expectation) and
      cos(u, u*), each with a delete-one-prompt jackknife standard error;
    - per region (all, think, answer), over valid actions: E|d|^2 (an upper
      bound on E|u*|^2), E|u|^2, E[u . d] (= E[u . u*]), the critic's
      expected gain 2 E[u . d] - E|u|^2 against its measured MSE(c) -
      MSE(c + u . eps), and cos lower bound E[u . d] / sqrt(E|u|^2 E|d|^2)."""
    rows, width, k = d.shape
    n = group
    if rows % n or n < 2:
        raise ValueError("rows hold whole groups of at least two")
    d, u, eps, g, c = d.double(), u.double(), eps.double(), g.double(), c.double()
    gp = g.view(-1, n)
    loo = ((gp.sum(1, keepdim=True) - gp) / (n - 1)).view(-1)
    score = (g - loo)[:, None, None] * eps

    def mean_z2(resid):
        z2 = []
        for t in range(width):
            r = resid[valid[:, t], t]
            sd = r.std(0, unbiased=True) if len(r) >= STEIN_MIN_ROWS else None
            if sd is not None and bool((sd > 0).all()):
                z2.append(((r.mean(0) / (sd / math.sqrt(len(r)))) ** 2).mean())
        return float(torch.stack(z2).mean()) if z2 else math.nan, len(z2)

    (z2, columns), (z2_zero, _) = mean_z2(score - d), mean_z2(score)
    d0 = d[:, 0].view(-1, n, k)
    phi = (d0.sum(1, keepdim=True) - d0) / (n - 1)
    sums = torch.stack([(score[:, 0].view(-1, n, k) * phi).sum((1, 2)), (d0 * phi).sum((1, 2))], 1)
    slope = float(sums[:, 0].sum() / sums[:, 1].sum())
    held = sums.sum(0) - sums
    reps = held[:, 0] / held[:, 1]
    slope_se = float(((len(reps) - 1) / len(reps) * (reps - reps.mean()).square().sum()).sqrt())
    var_g = gp.var(1, unbiased=True)
    energy = ((d.square().sum(-1) * valid).sum(1)).view(-1, n).mean(1)
    out = {"stein_check": {"mean_z2": z2, "mean_z2_zero_d": z2_zero, "columns": columns, "dims": k,
                           "min_rows": STEIN_MIN_ROWS,
                           "first_thought_slope": slope, "first_thought_slope_se": slope_se},
           "poincare": {"var_g": float(var_g.mean()), "derivative_energy": float(energy.mean()),
                        "ratio": float(var_g.mean() / energy.mean())}}
    u0 = shared_first_state(u, n)
    total = d0.sum(1)
    star = (total.square().sum(-1) - d0.square().sum((1, 2))) / (n * (n - 1))
    cross, own = (u0 * total / n).sum(-1), u0.square().sum(-1)
    per = torch.stack([star, own, cross, var_g], 1)  # (prompts, 4)

    def ratios(m):
        s, o, x, v = m.unbind(-1)
        cos = torch.where((o > 0) & (s > 0), x / (o * s.clamp_min(0)).sqrt(), torch.full_like(x, math.nan))
        return torch.stack([s / v, (2 * x - o) / v, cos, s, o, x, v], -1)

    point = ratios(per.mean(0))
    loo_means = (per.sum(0) - per) / (len(per) - 1)
    reps = ratios(loo_means)
    se = ((len(per) - 1) / len(per) * (reps - reps.mean(0)).square().sum(0)).sqrt()
    names = ("ceiling_r2", "critic_gain_r2", "cos_u_ustar", "ustar_sq", "u_sq", "u_dot_ustar", "var_g")
    out["first_thought"] = {name: float(point[i]) for i, name in enumerate(names)} | {
        f"{name}_se": float(se[i]) for i, name in enumerate(names)} | {"prompts": len(per)}
    q = c + (u * eps).sum(-1)
    gg = g[:, None].expand_as(c)
    for region, mask in (("all", valid), ("think", valid & think), ("answer", valid & ~think)):
        if not mask.any():
            continue
        dd, uu = d[mask], u[mask]
        dsq, usq = float(dd.square().sum(-1).mean()), float(uu.square().sum(-1).mean())
        ud = float((uu * dd).sum(-1).mean())
        out[region] = {"d_sq": dsq, "u_sq": usq, "u_dot_d": ud, "expected_gain": 2 * ud - usq,
                       "measured_gain": float(((gg - c).square() - (gg - q).square())[mask].mean()),
                       "cos_lower": ud / math.sqrt(usq * dsq) if usq > 0 and dsq > 0 else math.nan,
                       "actions": int(mask.sum())}
    return out


def gram_matrix(stack: Tensor, chunk: int = 1 << 18) -> Tensor:
    """(K, E, K, E) float64 inner products of (K, E, P) gradients, in
    column chunks (the U-statistics difference large same-batch terms)."""
    k, e, _ = stack.shape
    flat = stack.reshape(k * e, -1)
    gram = torch.zeros(k * e, k * e, dtype=torch.float64, device=stack.device)
    for i in range(0, flat.shape[1], chunk):
        part = flat[:, i:i + chunk].double()
        gram += part @ part.T
    return gram.view(k, e, k, e)


def u_statistics(gram: Tensor) -> tuple[Tensor, Tensor]:
    """From the (K, E, K, E) Gram matrix of K independent batches' gradients
    of E estimators: the (E, E) unbiased estimate of E g_X . E g_Y (the
    off-diagonal batch pairs only) and of E[g_X . g_Y] (the same batch)."""
    k = gram.shape[0]
    total = gram.sum((0, 2))
    same = torch.einsum("kxky->xy", gram)
    return (total - same) / (k * (k - 1)), same / k


def summary(dot: Tensor, second: Tensor, names: tuple[str, ...]) -> dict:
    """Each estimator's |E g|^2, E|g|^2, SNR = |E g|^2 / (E|g|^2 - |E g|^2),
    cos(E g, E g_ref) and ascent E g . E g_ref / |E g_ref|^2, the reference
    the first of ``names``. Either negative |E g|^2 estimate (all noise) gives NaN cos."""
    r = 0
    out = {}
    for i, name in enumerate(names):
        mean_sq, total = float(dot[i, i]), float(second[i, i])
        resolved = mean_sq > 0 and float(dot[r, r]) > 0
        out[name] = {"mean_sq": mean_sq, "second_moment": total,
                     "snr": mean_sq / (total - mean_sq) if total > mean_sq else math.inf,
                     "cos_ref": float(dot[i, r]) / math.sqrt(mean_sq * float(dot[r, r])) if resolved else math.nan,
                     "ascent_ref": float(dot[i, r]) / float(dot[r, r]) if float(dot[r, r]) > 0 else math.nan}
    return out


def jackknife(gram: Tensor, names: tuple[str, ...]) -> dict:
    """``summary`` with each statistic's delete-one-row jackknife standard
    error, the K rows of ``gram`` independent (the probe's are block means)."""
    k = gram.shape[0]
    point = summary(*u_statistics(gram), names)
    keep = torch.ones(k, dtype=torch.bool)
    reps = []
    for j in range(k):
        keep[j] = False
        reps.append(summary(*u_statistics(gram[keep][:, :, keep]), names))
        keep[j] = True
    for name in names:
        for stat in ("mean_sq", "snr", "cos_ref", "ascent_ref"):
            values = np.array([rep[name][stat] for rep in reps], dtype=np.float64)
            point[name][f"{stat}_se"] = float(np.sqrt((k - 1) / k * ((values - values.mean()) ** 2).sum()))
    return point


def gradient_summary(blocks: Tensor, per_block: int) -> dict:
    """``jackknife`` of (blocks, E, P) block means of ``per_block`` batches'
    gradients each, with each estimator's one-batch ``snr_batch`` (a block
    mean's noise power is 1 / per_block one batch's) and its SE."""
    out = jackknife(gram_matrix(blocks).cpu(), CREDITS)
    for credit in CREDITS:
        entry = out[credit]
        entry["snr_batch"], entry["snr_batch_se"] = entry["snr"] / per_block, entry["snr_se"] / per_block
    out["parameters"] = blocks.shape[-1]
    return out


def calibration(c: Tensor, q: Tensor, g: Tensor, think: Tensor, bins: int = 10) -> dict:
    """Per-action fit of the frozen critic on the probe's valid actions:
    action R^2 = 1 - MSE(Q) / MSE(c), overall and by region, and decile
    reliability of c and Q (bin mean prediction against bin mean G)."""
    def r2(mask):
        cq, cc = (float((g[mask] - x[mask]).square().mean()) for x in (q, c))
        return {"mse_q": cq, "mse_c": cc, "action_r2": 1 - cq / cc if cc > 0 else math.nan, "actions": int(mask.sum())}

    out = {"all": r2(torch.ones_like(think)), "think": r2(think), "answer": r2(~think)}
    for name, x in (("c", c), ("q", q)):
        edges = torch.from_numpy(np.quantile(x.float().numpy(), np.linspace(0, 1, bins + 1))).float()
        index = torch.bucketize(x.float(), edges[1:-1])
        out[f"reliability_{name}"] = [{"pred": float(x[index == b].mean()), "g": float(g[index == b].mean()),
                                       "n": int((index == b).sum())} for b in range(bins) if bool((index == b).any())]
    return out


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int, out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


# The capacity heads: (inputs, form, target). Inputs: ``h`` the critic's state,
# ``x`` = [h, mu, log sigma] with the actor's detached distribution. Forms:
# ``v`` a state value, ``q1`` c + u . eps, ``q2`` c + u . eps + v . He2(eps) / 2,
# ``qmlp`` an MLP on [inputs, eps], ``vmlp`` its state-only MLP, ``u`` / ``umlp``
# a regression of d = dG/d eps.
HEADS = {"v_h": ("h", "v", "g"), "q1_h": ("h", "q1", "g"), "q2_h": ("h", "q2", "g"),
         "v_x": ("x", "v", "g"), "q1_x": ("x", "q1", "g"), "q2_x": ("x", "q2", "g"),
         "vmlp_x": ("x", "vmlp", "g"), "qmlp_x": ("x", "qmlp", "g"),
         "u_h": ("h", "u", "d"), "u_x": ("x", "u", "d"), "umlp_x": ("x", "umlp", "d")}
# Each Q head's action R^2 is against its own state-only head.
ACTION_R2 = {"q1_h": "v_h", "q2_h": "v_h", "q1_x": "v_x", "q2_x": "v_x", "qmlp_x": "vmlp_x"}


def make_head(form: str, width: int, k: int, hidden: int) -> nn.Module:
    if form in ("v", "q1", "q2", "u"):
        return nn.Linear(width, {"v": 1, "q1": 1 + k, "q2": 1 + 2 * k, "u": k}[form])
    return MLP(width + (k if form == "qmlp" else 0), hidden, k if form == "umlp" else 1)


def head_prediction(form: str, head: nn.Module, x: Tensor, eps: Tensor) -> Tensor:
    """A capacity head's prediction: of G (``v``, ``vmlp``, ``q1``, ``q2``,
    ``qmlp``) or of d (``u``, ``umlp``)."""
    if form == "qmlp":
        return head(torch.cat([x, eps], -1))[:, 0]
    out = head(x)
    if form in ("u", "umlp"):
        return out
    if form in ("v", "vmlp"):
        return out[:, 0]
    k = eps.shape[1]
    pred = out[:, 0] + (out[:, 1:1 + k] * eps).sum(-1)
    return pred + 0.5 * (out[:, 1 + k:] * (eps.square() - 1)).sum(-1) if form == "q2" else pred


def fit_capacity(features: dict[str, Tensor], prompt: Tensor, *, seed: int, holdout: float = 0.2,
                 hidden: int = 256, steps: int = 6000, batch: int = 8192, lr: float = 1e-3, patience: int = 10,
                 eval_every: int = 100, heads: tuple[str, ...] = tuple(HEADS)) -> dict:
    """Held-out (by prompt) MSE of each of ``heads`` (``HEADS``) on
    ``features`` (h, x, eps, g, d; rows the valid actions), each fit by Adam
    with early stopping on a validation slice of the training prompts, the
    inputs standardized by the training rows' statistics. Also each Q head's
    action R^2 against its own V head and, for the eps-polynomial heads,
    ``_within`` against the same fit's c (= E_pi Q; paired, no second fit's
    error), each d head's held-out R^2 against the zero-init critic's u = 0,
    and with a d head as u over ``v_x``'s c, the action R^2 on G of Q = c +
    u . eps; every R^2 with a delete-one-prompt jackknife ``_se``."""
    gen = torch.Generator().manual_seed(seed)
    prompts = torch.unique(prompt)
    order = prompts[torch.randperm(len(prompts), generator=gen)]
    n_test, n_val = int(holdout * len(order)), int(holdout * len(order))
    test = torch.isin(prompt, order[:n_test].to(prompt.device))
    val = torch.isin(prompt, order[n_test:n_test + n_val].to(prompt.device))
    train = ~(test | val)
    inputs = {}
    for name in ("h", "x"):
        mean, sd = features[name][train].mean(0), features[name][train].std(0).clamp_min(1e-6)
        inputs[name] = (features[name] - mean) / sd
    eps, k = features["eps"], features["eps"].shape[1]
    out = {"actions": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())},
           "prompts": {"test": n_test, "val": n_val, "train": len(order) - n_test - n_val}}
    idx = train.nonzero()[:, 0]
    fitted, err, own = {}, {}, {}
    for name in heads:
        source, form, target = HEADS[name]
        x, y = inputs[source], features[target]
        torch.manual_seed(seed)
        head = make_head(form, x.shape[1], k, hidden).to(x.device)
        opt = torch.optim.Adam(head.parameters(), lr=lr)

        def mse(rows):
            diff = head_prediction(form, head, x[rows], eps[rows]) - y[rows]
            return (diff.square().sum(-1) if diff.dim() > 1 else diff.square()).mean()

        best, best_state, waited = math.inf, None, 0
        for step in range(steps):
            loss = mse(idx[torch.randint(len(idx), (batch,), device=x.device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % eval_every == 0:
                with torch.no_grad():
                    v = float(mse(val))
                if v < best:
                    best, best_state, waited = v, {n: t.detach().clone() for n, t in head.state_dict().items()}, 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
        head.load_state_dict(best_state)
        fitted[name] = head
        with torch.no_grad():
            e = head_prediction(form, head, x[test], eps[test]) - y[test]
            err[name] = e.square().sum(-1) if e.dim() > 1 else e.square()
            out[name] = {"val_mse": best, "test_mse": float(err[name].mean()), "steps": step + 1}
            if form in ("q1", "q2"):  # the head's own c = E_pi Q, paired with its Q on the same fit
                own[name] = (head(x[test])[:, 0] - y[test]).square()
    tp, g_test = prompt[test], features["g"][test]

    def put(key, num, den):
        out[key], out[f"{key}_se"] = ratio_r2(num, den, tp)

    for q, v in ACTION_R2.items():
        if q in err and v in err:
            put(f"action_r2_{q}", err[q], err[v])
        if q in own:
            put(f"action_r2_{q}_within", err[q], own[q])
    zero = features["d"][test].square().sum(-1)
    out["d_test_sq"] = float(zero.mean())
    with torch.no_grad():
        for name in [h for h in heads if HEADS[h][2] == "d"]:
            put(f"d_r2_{name}", err[name], zero)
            if "v_x" in fitted:
                c = head_prediction("v", fitted["v_x"], inputs["x"][test], eps[test])
                u = head_prediction(HEADS[name][1], fitted[name], inputs[HEADS[name][0]][test], eps[test])
                put(f"action_r2_{name}_over_v_x", (c + (u * eps[test]).sum(-1) - g_test).square(), err["v_x"])
    return out


def ratio_r2(num: Tensor, den: Tensor, prompt: Tensor) -> tuple[float, float]:
    """R^2 = 1 - sum num / sum den over rows (per-row squared errors of a
    model and its reference), with its delete-one-prompt jackknife SE
    (a prompt's rows are dependent; prompts are independent), conditional
    on the fitted heads: neither the fits' nor the split's variance."""
    _, inv = torch.unique(prompt, return_inverse=True)
    m = int(inv.max()) + 1
    pn = torch.zeros(m, dtype=torch.float64, device=num.device).index_add_(0, inv, num.double())
    pd = torch.zeros(m, dtype=torch.float64, device=num.device).index_add_(0, inv, den.double())
    reps = 1 - (pn.sum() - pn) / (pd.sum() - pd)
    se = ((m - 1) / m * (reps - reps.mean()).square().sum()).sqrt()
    return float(1 - pn.sum() / pd.sum()), float(se)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="an RL checkpoint with a BackboneQ critic")
    ap.add_argument("--pretrain", type=Path, required=True, help="the run's --pretrain (its digest is checked)")
    ap.add_argument("--plan-prefix", type=int, help="the run's --plan-prefix")
    ap.add_argument("--plan-size", type=int, help="the run's --plan-size")
    ap.add_argument("--out", type=Path, required=True, help="a NEW directory")
    ap.add_argument("--batches", type=int, default=1024, help="independent probe batches (K)")
    ap.add_argument("--blocks", type=int, default=32, help="contiguous blocks the K gradients are averaged in")
    ap.add_argument("--capacity-batches", type=int, default=32,
                    help="batches whose action derivatives are measured and whose actions the heads fit")
    ap.add_argument("--offset", type=int, default=0,
                    help="plan batches skipped past the checkpoint's consumed ones (its warmup's and iterations')")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.blocks < 3 or args.batches % args.blocks or not 0 < args.capacity_batches <= args.batches:
        ap.error("--blocks >= 3 (the jackknife) dividing --batches, and 0 < --capacity-batches <= --batches")
    return args


def warmup_batches(state: dict, prompts_per: int) -> int:
    """The plan batches a checkpoint's critic-only warmup consumed (rl's
    --q-warmup-seconds; its record's ``updates``, one batch each, 0 without
    a warmup): joint iteration ``it`` read plan batch updates + it, so
    updates + iter is the first batch the run never saw."""
    warmup = state.get("warmup")
    if warmup is None:
        return 0
    consumed = warmup["updates"]
    if warmup["done"] and consumed and warmup["joint_first_plan_position"] != consumed * prompts_per:
        raise SystemExit("the checkpoint's warmup record disagrees with its plan cursor")
    return consumed


def load_probe(args, device) -> SimpleNamespace:
    """The frozen run at ``args.checkpoint`` as the probe reads it: its
    environment, plan and first unseen batch, the actor (its trained
    parameters set to require gradients), std head, decoder and critic,
    each checked against the run's contract."""
    from .rl import policy_parameters

    state, digest = load_parent(args.checkpoint)
    if "contract" not in state or "actor" not in state:
        raise SystemExit("the probe reads a latest.pt or milestone_iter{N}.pt (final.pt keeps the actor "
                         "under 'model', not 'actor')")
    contract = state["contract"]
    if contract.get("value", {}).get("schema") != CRITIC_SCHEMA:
        raise SystemExit("the checkpoint has no own-backbone q critic")
    if contract["decoder_policy"].get("training_reward") != "E[R | z]":
        raise SystemExit("the probe's return is the exact marginal E[R | z]")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    if pre.digest != contract["parents"]["pretrain"]:
        raise SystemExit("--pretrain is not the run's parent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=contract.get("think", {}).get("slots", 0))
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=args.plan_size,
                     seed=contract["prompt_plan"]["seed"], prefix=args.plan_prefix)
    if plan.contract() != contract["prompt_plan"]:
        raise SystemExit("the plan differs from the run's (--plan-size / --plan-prefix)")
    group, prompts_per = contract["rollout"]["group"], contract["rollout"]["prompts"]
    consumed = warmup_batches(state, prompts_per)
    start = consumed + state["iter"] + args.offset
    if (start + args.batches) * prompts_per > len(plan.indices):
        raise SystemExit("the plan holds too few unseen batches past the checkpoint")

    actor = pre.model.eval().requires_grad_(False)
    actor.load_state_dict(state["actor"])
    decoder, _ = load_grader(None, actor, device)
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    decoder.requires_grad_(False)
    std_head = P.ThoughtStd(actor.cfg.dim, actor.cfg.latent_dim, contract["policy"]["initial_std"]).to(device)
    std_head.load_state_dict(state["thought_std"])
    std_head.eval()
    critic = P.BackboneQ(actor).to(device)
    critic.load_state_dict(state["value"])
    critic.requires_grad_(False)
    params, _ = policy_parameters("latent", actor, decoder, bool(contract["trained"]["encoder"]), False)
    std_params = list(std_head.parameters())
    for p in std_params:
        p.requires_grad_(True)
    return SimpleNamespace(state=state, digest=digest, env=env, plan=plan, group=group, prompts_per=prompts_per,
                           start=start, warmup_batches=consumed, actor=actor, decoder=decoder, std_head=std_head, critic=critic,
                           params=params, std_params=std_params)


def probe_batch(pr, it: int, seed: int):
    """Plan batch ``it``'s rollout (its rewards E[R | z] in float32), the
    float64 E[R | z] MaxRL reads, and the answer lattice, on the probe's own
    seed stream."""
    device = pr.critic.head.weight.device
    prompts = pr.env.train.select(pr.plan.indices[it * pr.prompts_per:(it + 1) * pr.prompts_per])
    gen = torch.Generator(device=device).manual_seed(PROBE_SEED_DOMAIN + (seed << 32) + it)
    lattice = pr.env.answer_lattice(prompts, pr.group, device)
    with torch.no_grad():
        ro = pr.env.rollout(pr.actor, pr.decoder, prompts, std=pr.std_head, generator=gen, group=pr.group,
                            horizon=lattice.horizon)
        g = expected_exact_match(pr.decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
        ro.rewards = g.float()
    return ro, g, lattice


def main(argv=None):
    from .rl import latent_policy, leave_one_out_mean, q_advantage, q_features, q_weights

    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pr = load_probe(args, device)
    state, digest, group, prompts_per, start = pr.state, pr.digest, pr.group, pr.prompts_per, pr.start
    actor, decoder, std_head, critic, params, std_params = (
        pr.actor, pr.decoder, pr.std_head, pr.critic, pr.params, pr.std_params)
    groups = {"actor": params, "std": std_params}

    # Block means of the batches' gradients: independent, each with mean E g.
    per_block = args.batches // args.blocks
    grads = {name: torch.zeros(args.blocks, len(CREDITS), sum(p.numel() for p in ps), device=device)
             for name, ps in groups.items()}
    cal = {k: [] for k in ("c", "q", "g", "think", "c0", "level", "loo")}
    cap = {k: [] for k in ("h", "x", "eps", "g", "d", "prompt")}
    sig = {k: [] for k in ("d", "u", "eps", "g", "c", "valid", "think")}
    checks = []
    per_batch = []
    log = open(args.out / "batches.jsonl", "w")
    t0 = time.perf_counter()
    for b in range(args.batches):
        it = start + b
        ro, g, lattice = probe_batch(pr, it, args.seed)
        with torch.no_grad():
            mx = maxrl_coefficients(g, group)
            w, level = (group * mx.decoder).float(), mx.level.float()
            actions, _, eps, valid = ro.actions()
            with torch.autocast("cuda", torch.bfloat16):
                h = critic.states(ro)
            out = critic.head(h.float())
            c, u = out[..., 0], out[..., 1:]
            q = c + (u * eps.float()).sum(-1)
            features, plain = q_features(ro.rewards, level, c)
            cv = q_advantage(features, plain, q_weights(features, plain, valid, group, w), w)
        coefs = credit_coefficients(ro.rewards, level, w, c, q, valid, cv)
        mu, std = latent_policy(actor, std_head, ro)
        logp = P.log_prob(actions, mu, std)
        surrogates = {name: ((coefs[name].detach() * logp) * valid).sum(-1).mean() for name in CREDITS}
        surrogates["qprop"] = surrogates["qprop"] + (qprop_analytic(w, u, std.detach(), mu) * valid).sum(-1).mean()
        batch_actor = []
        for e, name in enumerate(CREDITS):
            flat = torch.autograd.grad(surrogates[name], params + std_params, retain_graph=e < len(CREDITS) - 1)
            batch_actor.append(torch.cat([x.flatten() for x in flat[:len(params)]]))
            grads["actor"][b // per_block, e] += batch_actor[-1] / per_block
            grads["std"][b // per_block, e] += torch.cat([x.flatten() for x in flat[len(params):]]) / per_block
        think = torch.zeros_like(valid)
        think[:, :ro.think] = True
        for key, x in (("c", c), ("q", q), ("g", ro.rewards[:, None].expand_as(c)), ("think", think)):
            cal[key].append(x[valid].float().cpu() if key != "think" else x[valid].cpu())
        cal["c0"].append(c[::group, 0].float().cpu())
        cal["level"].append(ro.rewards.view(-1, group).float().cpu())
        cal["loo"].append(leave_one_out_mean(ro.rewards, group).cpu())
        if b < args.capacity_batches:
            d, check = action_derivatives(actor, std_head, decoder, ro, lattice)
            check_replay(check, f"plan batch {it}")
            shared_first_state(u, group)
            checks.append(check)
            for key, x in (("d", d), ("u", u), ("eps", eps), ("g", ro.rewards), ("c", c), ("valid", valid),
                           ("think", think)):
                sig[key].append(x.detach().cpu())
            row = torch.arange(len(ro.rewards), device=device)[:, None].expand_as(valid)
            context = torch.cat([h.float(), mu.detach(), std.detach().log()], -1)
            for key, value in (("h", h.float()), ("x", context), ("eps", eps.float()), ("d", d)):
                cap[key].append(value[valid].float())
            cap["g"].append(ro.rewards[:, None].expand_as(c)[valid].float())
            cap["prompt"].append((it * prompts_per + row // group)[valid])
        per_batch.append({"iter": it, "return_mean": float(ro.rewards.mean()),
                          "cos_same_batch": {name: float(F.cosine_similarity(
                              batch_actor[e], batch_actor[0], dim=0)) for e, name in enumerate(CREDITS)}})
        log.write(json.dumps(per_batch[-1]) + "\n")
        log.flush()
        print(f"probe batch {b + 1}/{args.batches}: return {per_batch[-1]['return_mean']:.4f}", flush=True)
    log.close()

    result = {"schema": SCHEMA, "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
              "checkpoint_iter": state["iter"], "warmup_batches": pr.warmup_batches, "offset": args.offset,
              "plan_batches": [start, start + args.batches],
              "group": group, "prompts": prompts_per, "credits": list(CREDITS), "unbiased": list(UNBIASED),
              "blocks": args.blocks, "capacity_batches": args.capacity_batches,
              "seed_domain": PROBE_SEED_DOMAIN, "seed": args.seed, "replay_tolerance": REPLAY_TOLERANCE,
              "sources": {
                  name: sha256_file(Path(__file__).with_name(name)) for name in (
                      "q_credit_probe.py", "action_derivatives.py", "rl.py", "policy.py", "env.py", "text.py", "maxrl.py", "marginal.py")}}

    def save():
        """probe.json as far as it is measured (each section on completion)."""
        result["seconds"] = time.perf_counter() - t0
        tmp = args.out / "probe.json.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(args.out / "probe.json")

    for name, stack in grads.items():
        result[f"gradient_{name}"] = gradient_summary(stack, per_block)
        save()
    del grads
    cos = np.array([[r["cos_same_batch"][n] for n in CREDITS] for r in per_batch])
    result["cos_same_batch_actor"] = {n: {"mean": float(cos[:, i].mean()), "sd": float(cos[:, i].std())}
                                      for i, n in enumerate(CREDITS)}
    c, q, g, think = (torch.cat(cal[k]) for k in ("c", "q", "g", "think"))
    result["calibration"] = calibration(c, q, g, think)
    level = torch.cat(cal["level"])
    c0, loo = torch.cat(cal["c0"]), torch.cat(cal["loo"]).view(-1, group)
    mean, var = level.mean(1), level.var(1, unbiased=True)
    # Each prompt's error against its group mean, less the mean's own sampling variance.
    result["prompt_value"] = {"c0_sq_err_debiased": float(((c0 - mean).square() - var / group).mean()),
                              "loo_sq_err": float((level - loo).square().mean()),
                              "c0_row_sq_err": float((level - c0[:, None]).square().mean())}
    result["replay"] = {key: max(ch[key] for ch in checks) for key in checks[0]}
    save()
    # Batches differ in width (their answers' horizons): pad the columns invalid.
    columns = {k: pad_columns(sig[k], value=False if k in ("valid", "think") else 0) for k in sig if k != "g"}
    result["signal"] = stein_signal(*(columns[k] if k != "g" else torch.cat(sig["g"])
                                      for k in ("d", "u", "eps", "g", "c", "valid", "think")), group)
    save()
    del sig, columns
    features = {k: torch.cat(cap[k]) for k in ("h", "x", "eps", "g", "d")}
    result["capacity"] = fit_capacity(features, torch.cat(cap["prompt"]), seed=args.seed)
    save()
    print(json.dumps({k: result[k] for k in ("gradient_actor", "replay", "signal", "prompt_value", "capacity")},
                     indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
