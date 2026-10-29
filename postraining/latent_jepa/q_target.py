"""The Q critic's regression targets for Q = c + u . eps (``policy.BackboneQ``).

``return``: the drill's loss, (Q - G)^2 at every valid action, G the row's
return E[R | z].

``stein``: (G - c)^2 + |u - d|^2, d_t = dG/d eps_t the exact per-sample
derivative of the return through the whole causal rollout
(``q_credit_probe.action_derivatives``). Per sample, at a state s_t, the two
losses' gradients agree in expectation over the action's noise eps_t ~ N(0, I)
(the critic's parameters fixed):

  d/dc: E[2 (c + u . eps - G)]         = 2 (c - V(s_t))      both;
  d/du: E[2 (c + u . eps - G) eps]     = 2 (u - E[G eps])    return,
        E[2 (u - d)]                   = 2 (u - E[d])        stein,

and E[G eps_t | s_t] = E[d_t | s_t] = u*_t by Stein's lemma (G is smooth in
eps_t). So ``stein`` is the same critic objective, its fixed point and every
expected step included; only the estimator of u's gradient changes, from G's
projection on eps (its noise every later action's and the decoder's) to the
derivative itself. Backbone gradients follow by the chain rule, linear in
both heads' errors.
"""

from __future__ import annotations

from torch import Tensor

TARGETS = ("return", "stein")


def q_loss(target: str, c: Tensor, u: Tensor, eps: Tensor, returns: Tensor, valid: Tensor,
           d: Tensor | None = None) -> Tensor:
    """The mean over valid actions of ``target``'s per-action loss: c (B, W),
    u, eps, d (B, W, k), returns (B,), valid (B, W)."""
    g = returns[:, None].detach()
    if target == "return":
        per = (c + (u * eps).sum(-1) - g).square()
    elif target == "stein":
        if d is None:
            raise ValueError("the stein target reads the action derivatives d")
        per = (c - g).square() + (u - d.detach()).square().sum(-1)
    else:
        raise ValueError(f"unknown q target {target!r}")
    m = valid.to(per.dtype)
    return (per * m).sum() / m.sum().clamp_min(1)
