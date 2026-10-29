"""MaxRL (Tajwar et al., arXiv 2602.02710v3, Algorithm 1) integrated
exactly over the sampled decoder's token draws.

Algorithm 1 on one prompt's N trajectories with binary rewards r_i,
K = sum r_i: the gradient sum_i (r_i / K - 1 / N) S_i if K > 0, else 0,
where S_i is trajectory i's score. Its expectation is the gradient of
J_{N-1}(p) = -sum_{k=1}^{N-1} (1 - p)^k / k (the paper's Appendix D:
N = 16 targets J_15), with p the prompt's success probability.

Here the latent actions are drawn once and the decoder's token draws are
integrated out (``marginal.py``): given the latents z, r_i ~ Bernoulli(q_i)
independently, q_i = E[R | z_i]. With K_-i = sum_{j != i} r_j, the
tower property gives Algorithm 1's conditional expectation exactly:

  actor:   a_i = E[r_i / K; K > 0 | z] - P(K > 0 | z) / N
               = q_i I_i - (1 - P0) / N,
  decoder: c_i = I_i - P0_-i / N, the coefficient of grad q_i,

where I_i = E[1 / (1 + K_-i)] = int_0^1 prod_{j != i} (1 - q_j + q_j t) dt,
P0 = prod_j (1 - q_j) and P0_-i = prod_{j != i} (1 - q_j). The decoder term
is E[(r_i / K - 1 / N) 1(K > 0) T_i] for the token score T_i:
E[r_i T_i] = grad q_i, and the gate's 1 / N part gives P0_-i grad q_i / N.
The c_i are the derivatives of F(q) = E_r[H_K - 1(K > 0) / N], H_K the
K-th harmonic number, and the a_i are Algorithm 1's conditional
expectations, unbiased for the same gradient: the update estimates the
gradient of E_z F = sum_{k=1}^{N-1} (1 - (1 - p)^k) / k, J_{N-1} up to a
constant, at p = E_z q. The bounds: N a_i in [-1, N - 1], N c_i in
[1, N - 1]. Binary q reduces exactly to Algorithm 1. This is not the ratio
(q_i - mean q) / mean q, which is no conditional expectation of the
binary algorithm (the paper's M.4 tries that ratio on continuous rewards
without a finite-N theory).

Since I_i and P0_-i do not depend on q_i, N a_i is affine in q_i:

  N a_i = N c_i (q_i - m_i),   m_i = (1 - P0_-i) / (N c_i),

with the weight N c_i and the level m_i functions of the other rows only:
Algorithm 1 is a weighted REINFORCE with its own leave-one-out baseline. A
critic control variate enters only by replacing m_i with any b_t that does
not depend on the action it multiplies (``rl.q_features``), outside the
normalization: the weight, the decoder term and the expected gradient stay
Algorithm 1's. Binary rewards with k other successes: m_i = (k + 1) / N for
k > 0 and 0 for k = 0.

I_i's integrand is a polynomial of degree N - 1 in t, so ceil(N / 2)
Gauss-Legendre nodes integrate it exactly up to rounding. The
leave-one-out products are prefix and suffix products (no division, exact
at q = 0 or 1), in float64.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .telemetry import to_device


ROUNDING = 1e-6  # float32 log-softmax rounding a probability may carry


@lru_cache(maxsize=8)
def _nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1], exact to degree 2n - 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def leave_one_out_products(factors: Tensor) -> Tensor:
    """(..., N) products over j != i of ``factors`` (..., N), by prefix and suffix products."""
    ones = torch.ones_like(factors[..., :1])
    prefix = torch.cat([ones, factors[..., :-1]], -1).cumprod(-1)
    suffix = torch.cat([factors[..., 1:], ones], -1).flip(-1).cumprod(-1).flip(-1)
    return prefix * suffix


class MaxRL(NamedTuple):
    actor: Tensor  # (B,) a_i
    decoder: Tensor  # (B,) c_i
    any_success: Tensor  # (G,) P(K > 0 | z)
    level: Tensor  # (B,) m_i, with N a_i = N c_i (q_i - m_i)


def maxrl_coefficients(q: Tensor, group: int) -> MaxRL:
    """(B,) actor coefficients a_i, decoder coefficients c_i and levels m_i,
    float64, of each row's success probability ``q`` (B,) in prompt-major
    groups of ``group``: Algorithm 1's gradient sum_i (a_i S_i + c_i grad q_i)
    per group, its exact expectation over the decoder's draws; and (G,) each
    group's P(K > 0 | z)."""
    if group < 2:
        raise ValueError("MaxRL compares a prompt's trajectories: a group of 2 or more")
    q = q.detach().double().view(-1, group)
    # E[R | z] sums float32 softmax paths: a confident decoder can round a hair past 1 (or below 0).
    if not bool(((q >= -ROUNDING) & (q <= 1 + ROUNDING)).all()):
        raise ValueError("q are success probabilities")
    q = q.clamp(0.0, 1.0)
    x, w = (to_device(torch.as_tensor(v, dtype=torch.float64), q.device) for v in _nodes((group + 1) // 2))
    # (G, nodes, N): 1 - q_j + q_j t at each node t; I_i the weighted sum of the leave-one-out products.
    factors = 1 - q[:, None, :] + q[:, None, :] * x[None, :, None]
    integral = (leave_one_out_products(factors) * w[None, :, None]).sum(1)
    p0_without = leave_one_out_products(1 - q)
    # 1 - prod(1 - q_j) without cancellation: -expm1(sum log1p(-q_j)), exactly 1 if any q_j = 1.
    any_success = -torch.expm1(torch.log1p(-q).sum(-1, keepdim=True))
    actor = q * integral - any_success / group
    decoder = integral - p0_without / group
    level = (1 - p0_without) / (group * decoder)
    return MaxRL(actor.reshape(-1), decoder.reshape(-1), any_success[:, 0], level.reshape(-1))
