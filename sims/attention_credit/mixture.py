"""A mixture scout: exact hard-attention evidence, kept out of the read.

Why. Two facts from the sweeps (NOTES 2026-11-12):

* The posterior credit rules escape a lock that the exact gradient cannot,
  because their update is normalised over keys: when the locked key fails to
  explain the label, the posterior must put its mass somewhere else. With A
  held fixed, ``posterior_cal_half`` is the gradient of a tempered power mean
  of single-key experts, a first-order stand-in for the hard-attention mixture
  ``sum_z prior(z) L(y | z)``.
* Their update lands on wq and wk, which every task shares, and sharpens every
  head; from scratch they damage the spread (average) task.

So the evidence should come from the exact mixture likelihood, and should be
accumulated in parameters that are never read. The scout is

    prior    pi(z | x) = softmax_z(W_sq q_in . W_sk k_z / sqrt(dh))
    expert   L(y | z, x) = softmax_y(U LN(GELU(P v_z + R q_in)))

on the read's detached ln_q, ln_k and ln_v features, trained on the exact
mixture likelihood ``-log sum_z pi(z|x) L(y|z,x)`` over every key (enumerated:
T = 512 is cheap). The expert is trained on single-key reads, so its
likelihoods are on-distribution, which ``marg`` (the soft readout fed one key)
was not. Its posterior

    q(z | x, y) = softmax_z(log pi + log L(y | z, x))

singles out the keys that explain this label. One label cannot tell the
binding key from a chance holder of the token y; the prior can, because only
the binding has a fixed (cue, previous token) relation to the query, so its
share of the prior's gradient is consistent across rows while a chance
holder's random-walks (EM alignment learns the same way).

Attention learns from the scout by distillation (``mix_distill``): head 0's
scores get ``lambda * KL(target || softmax(s))``, with the target the
posterior (``mix_target="posterior"``) or the label-free prior (``"prior"``).
Every Bayes predictor in this sim is a mixture of single-key reads (retrieve
and local read one key, average reads its marked keys uniformly), so the
mixture's optimum is the read's optimum and the target is unbiased here. In a
model whose reads compute features rather than copy, it would not be.

The scout trains through the lock. With ``mix_lock`` its prior is locked as
attention is, which is the honest test: an explorer that had the same history.
Distillation is off during the lock, as every credit rule is.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .credit import rank_against
from .ensemble import EnsembleLayerNorm, EnsembleLinear, by_member, member_generator, member_means, normal_

MIXTURE_SEED_OFFSET = 50_000_017  # its init stream, apart from the model's


class MixtureScout(nn.Module):
    def __init__(self, model, n_out: int):
        super().__init__()
        E, d, dh = model.members, model.cfg.d_model, model.cfg.d_head
        self.d_head = dh
        self.wq = EnsembleLinear(E, d, dh, bias=False)
        self.wk = EnsembleLinear(E, d, dh, bias=False)
        self.p = EnsembleLinear(E, d, d)
        self.r = EnsembleLinear(E, d, d, bias=False)
        self.ln = EnsembleLayerNorm(E, d)
        self.u = EnsembleLinear(E, d, n_out)
        with torch.no_grad():
            # The prior starts as head 0's own scorer; the expert from its own stream.
            self.wq.weight.copy_(model.wq.weight[:, :dh])
            self.wk.weight.copy_(model.wk.weight[:, :dh])
            for e, seed in enumerate(model.seeds):
                gen = member_generator(seed + MIXTURE_SEED_OFFSET)
                for lin in (self.p, self.r, self.u):
                    normal_(lin.weight[e], d**-0.5, gen)

    def forward(
        self, qin: torch.Tensor, kin: torch.Tensor, vin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """log pi (B, Q, T) and log L (B, Q, T, C), from detached features."""
        qin, kin, vin = qin.detach(), kin.detach(), vin.detach()
        log_prior = torch.log_softmax(self.wq(qin) @ self.wk(kin).transpose(-1, -2) / self.d_head**0.5, -1)
        h = F.gelu(self.p(vin)[:, None] + self.r(qin)[:, :, None])  # (B, Q, T, d)
        return log_prior, torch.log_softmax(self.u(self.ln(h)), -1)


def mixture_terms(
    log_prior: torch.Tensor, loglik: torch.Tensor, targets: torch.Tensor, members: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scout's loss (each member's mean NLL, summed) and its posterior over
    keys for the observed labels, (B, Q, T), detached."""
    ll = loglik.gather(-1, targets[:, :, None, None].expand(*loglik.shape[:-1], 1))[..., 0]  # (B, Q, T)
    joint = log_prior + ll
    nll = -torch.logsumexp(joint, -1)
    return member_means(nll, members).sum(), torch.softmax(joint.detach(), -1)


def distill_loss(scores: torch.Tensor, target: torch.Tensor, members: int) -> torch.Tensor:
    """``KL(target || softmax(scores))`` up to the target's entropy, on head 0's
    scores (B, H, Q, T), each member's mean over rows, summed. It bypasses
    CreditSoftmax, as the lock does, so it never enters the recorded advantages."""
    logp = torch.log_softmax(scores[:, 0], -1)
    ce = -(target * logp.masked_fill(target == 0, 0.0)).sum(-1)
    return member_means(ce, members).sum()


@torch.no_grad()
def record_mixture(log_prior: torch.Tensor, posterior: torch.Tensor, relevant: torch.Tensor, state) -> None:
    """Per member and query, over rows that have answer keys:

    * ``mix_prior_rank``: fraction of other keys whose prior is at least the
      answer's (ties against it); 0 means the scout's prior singles it out
      without the label, which is what attention is distilled toward;
    * ``mix_prior_mass`` and ``mix_post_mass``: the prior's and the posterior's
      mass on the answer keys.
    """
    rel = relevant.to(log_prior.dtype)
    n_rel = rel.sum(-1)
    has = (n_rel > 0).to(log_prior.dtype)
    answer = (log_prior * rel).sum(-1) / n_rel.clamp_min(1)
    rank = rank_against(log_prior, answer, 1 - rel)
    E = state.members
    w = by_member(has, E)

    def by_query(x: torch.Tensor) -> torch.Tensor:
        return (by_member(x, E) * w).sum(1) / w.sum(1).clamp_min(1)

    state.telemetry["mix_prior_rank_by_query"] = by_query(rank)
    state.telemetry["mix_prior_mass_by_query"] = by_query((log_prior.exp() * rel).sum(-1))
    state.telemetry["mix_post_mass_by_query"] = by_query((posterior * rel).sum(-1))
