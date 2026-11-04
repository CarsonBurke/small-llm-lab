"""The exact-match reward of the categorical prototype decoder, marginalized
over its token draws.

The latent policy feeds back z, never the decoded token, so given a row's
answer latents z_1..z_H the tokens are independent draws t_j ~ Cat(. | z_j)
and the rollout's latents do not depend on them. The reward is exact string
match of the bytes before the first ``</answer>`` (``text.grade``; any
segmentation of the gold bytes into text tokens counts, as ``env.recoverable``
admits). Its expectation over the token draws is then a sum over the paths
of a byte lattice of the gold answer:

  E[R | z] = sum_j alpha_j[n] p_j(</answer>),
  alpha_0[0] = 1,  alpha_{j+1}[b'] = sum over text tokens v with bytes
               gold[b:b'] of alpha_j[b] p_j(v),

where alpha_j[b] is the probability that the first j tokens spell exactly
the first b of the gold answer's n bytes, and only slots the row has
(``valid``) take part. A correct answer takes at most n text tokens and its
``</answer>``, so every slot past n + 1 leaves E[R | z] unchanged: the
rollout's latents run to ``horizon`` = n + 1 slots (or the row's window),
whatever any decoded token is.

E[R | z] is the expected reward of the sampled decoder policy exactly, with
no token-draw noise in it, and differentiable in the decoder: the gradient
of E[R] with respect to the prototypes is E_z[grad E[R | z]], with no
likelihood ratio. Probabilities run in float64; a path below its range
contributes zero, as its gradient effectively does.

On CUDA the recursion runs as one Triton program per row, forward and
backward (``_ExpectedExactMatch``): the slot loop stays in registers, so a
call is a constant number of launches whatever the horizon. The backward
runs the adjoint recursion
  beta_j[b] = [j valid] (p_j(</answer>) [b = n] + sum over edges b -> b' by
              v of p_j(v) beta_{j+1}[b']),  beta_A = 0,
with dE/dlog p_j(v) = p_j(v) sum over its edges b -> b' of alpha_j[b]
beta_{j+1}[b'] and dE/dlog p_j(</answer>) = [j valid] alpha_j[n]
p_j(</answer>). Every sum is a reduction within one program (edges sharing a
token are summed before the one store), so nothing is accumulated atomically
and the result is deterministic. ``reference`` is the torch form (the CPU
path), the dense contractions it must match.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from . import vocab as V
from .telemetry import to_device


@dataclass
class AnswerLattice:
    """Each row's gold-answer byte lattice, edges padded to E: an edge goes
    from byte offset ``src`` to ``dst`` by text token ``token``."""

    src: Tensor  # (B, E)
    dst: Tensor  # (B, E)
    token: Tensor  # (B, E)
    edge: Tensor  # (B, E) real edges
    length: Tensor  # (B,) gold bytes n
    end_answer: int
    max_length: int  # max(length), held on the host

    @property
    def horizon(self) -> Tensor:
        """(B,) the slots that can matter: n text tokens at most, then ``</answer>``."""
        return self.length + 1


class LatticeBuilder:
    """Builds ``AnswerLattice`` rows for a vocabulary's text tokens."""

    def __init__(self, vocab: V.Vocabulary):
        self.end_answer = vocab.end_answer
        if vocab.end_answer < vocab.text_ids:
            # The kernel's backward stores the stop gradient apart from the edges'.
            raise ValueError("</answer> is a text token")
        ids: dict[bytes, list[int]] = {}
        for token in range(vocab.text_ids):
            piece = vocab.token_bytes(token)
            if not piece:
                # An empty token could pad a correct spelling anywhere: no lattice, and no n + 1 horizon.
                raise ValueError(f"text token {token} has no bytes")
            ids.setdefault(piece, []).append(token)
        self.ids = {piece: tuple(tokens) for piece, tokens in ids.items()}
        self.longest = max(map(len, self.ids))
        self.edges = lru_cache(maxsize=1 << 16)(self._edges)

    def _edges(self, gold: bytes) -> tuple[tuple[int, int, int], ...]:
        out = []
        for start in range(len(gold)):
            for end in range(start + 1, min(len(gold), start + self.longest) + 1):
                out.extend((start, end, token) for token in self.ids.get(gold[start:end], ()))
        return tuple(out)

    def __call__(self, answers: list[str], device) -> AnswerLattice:
        golds = [a.encode("utf-8") for a in answers]
        edges = [self.edges(g) for g in golds]
        width = max(1, max(map(len, edges)))
        table = torch.zeros(len(golds), width, 3, dtype=torch.long)
        edge = torch.zeros(len(golds), width, dtype=torch.bool)
        for r, row in enumerate(edges):
            if row:
                table[r, :len(row)] = torch.tensor(row)
                edge[r, :len(row)] = True
        # Pinned, non-blocking copies: building a batch's lattices never waits on the device.
        table, edge = to_device(table, device), to_device(edge, device)
        length = to_device(torch.tensor([len(g) for g in golds], dtype=torch.long), device)
        return AnswerLattice(table[..., 0], table[..., 1], table[..., 2], edge, length, self.end_answer,
                             max(map(len, golds)))


def reference(logp: Tensor, valid: Tensor, lattice: AnswerLattice) -> Tensor:
    """``expected_exact_match`` as dense torch contractions, one slot at a
    time: the CPU path, and what the CUDA kernels must match."""
    rows, slots, _ = logp.shape
    edge_p = logp.gather(-1, lattice.token[:, None, :].expand(rows, slots, -1)).double().exp() * lattice.edge[:, None, :]
    stop_p = logp[..., lattice.end_answer].double().exp()
    offsets = lattice.max_length + 1
    # Each edge's destination one-hot (B, E, N): a contraction, not an atomic
    # scatter, so the sum is deterministic (exact resume).
    into = F.one_hot(lattice.dst, offsets).double()
    alpha = F.one_hot(torch.zeros(rows, dtype=torch.long, device=logp.device), offsets).double()
    total = torch.zeros(rows, dtype=torch.float64, device=logp.device)
    full = lattice.length[:, None]
    for j in range(slots):
        live = valid[:, j]
        total = total + torch.where(live, alpha.gather(1, full)[:, 0] * stop_p[:, j], 0.0)
        step = torch.einsum("be,ben->bn", alpha.gather(1, lattice.src) * edge_p[:, j], into)
        alpha = torch.where(live[:, None], step, torch.zeros_like(step))
    return total


@triton.jit
def _row(src_ptr, dst_ptr, token_ptr, edge_ptr, length_ptr, s_lb, s_le, s_mb, s_me, s_n, b, edges,
         BLOCK_E: tl.constexpr, BLOCK_N: tl.constexpr):
    """Row b's lattice: the edges' source and destination one-hots (E, N),
    their tokens, which edges are real, and the gold length n."""
    re = tl.arange(0, BLOCK_E)
    rn = tl.arange(0, BLOCK_N)
    emask = re < edges
    src = tl.load(src_ptr + b * s_lb + re * s_le, mask=emask, other=-1)
    dst = tl.load(dst_ptr + b * s_lb + re * s_le, mask=emask, other=-1)
    token = tl.load(token_ptr + b * s_lb + re * s_le, mask=emask, other=-1)
    real = tl.load(edge_ptr + b * s_mb + re * s_me, mask=emask, other=0) != 0
    n = tl.load(length_ptr + b * s_n)
    return src[:, None] == rn[None, :], dst[:, None] == rn[None, :], token, real, rn == n, emask


@triton.jit
def _slot(logp_ptr, valid_ptr, s_pb, s_pa, s_vb, s_va, b, j, token, real, emask, end_answer):
    """Slot j of row b: whether it is valid, p_j(</answer>) and each edge's p_j(v) (0 off the lattice)."""
    live = tl.load(valid_ptr + b * s_vb + j * s_va) != 0
    stop = tl.exp(tl.load(logp_ptr + b * s_pb + j * s_pa + end_answer).to(tl.float64))
    lp = tl.load(logp_ptr + b * s_pb + j * s_pa + token, mask=emask, other=0.0).to(tl.float64)
    return live, stop, tl.where(real, tl.exp(lp), 0.0)


@triton.jit
def _forward_kernel(logp_ptr, valid_ptr, src_ptr, dst_ptr, token_ptr, edge_ptr, length_ptr, total_ptr, alpha_ptr,
                    slots, edges, end_answer, s_pb, s_pa, s_vb, s_va, s_lb, s_le, s_mb, s_me, s_n,
                    RECORD: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    from_src, into, token, real, at_n, emask = _row(src_ptr, dst_ptr, token_ptr, edge_ptr, length_ptr,
                                                    s_lb, s_le, s_mb, s_me, s_n, b, edges, BLOCK_E, BLOCK_N)
    rn = tl.arange(0, BLOCK_N)
    alpha = tl.where(rn == 0, 1.0, 0.0).to(tl.float64)
    total = tl.full((), 0.0, tl.float64)
    for j in range(slots):
        live, stop, p = _slot(logp_ptr, valid_ptr, s_pb, s_pa, s_vb, s_va, b, j, token, real, emask, end_answer)
        if RECORD:
            tl.store(alpha_ptr + (b * slots + j) * BLOCK_N + rn, alpha)
        total += tl.where(live, tl.sum(tl.where(at_n, alpha, 0.0)) * stop, 0.0)
        # alpha[src_e] by its one-hot (exact: one nonzero term), then each destination's sum over its edges.
        flow = tl.sum(tl.where(from_src, alpha[None, :], 0.0), 1) * p
        alpha = tl.where(live, tl.sum(tl.where(into, flow[:, None], 0.0), 0), 0.0)
    tl.store(total_ptr + b, total)


@triton.jit
def _backward_kernel(logp_ptr, valid_ptr, src_ptr, dst_ptr, token_ptr, edge_ptr, length_ptr, grad_total_ptr,
                     alpha_ptr, grad_ptr, slots, edges, end_answer, s_pb, s_pa, s_vb, s_va, s_lb, s_le, s_mb, s_me,
                     s_n, s_gt, s_db, s_da, BLOCK_E: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    from_src, into, token, real, at_n, emask = _row(src_ptr, dst_ptr, token_ptr, edge_ptr, length_ptr,
                                                    s_lb, s_le, s_mb, s_me, s_n, b, edges, BLOCK_E, BLOCK_N)
    rn = tl.arange(0, BLOCK_N)
    re = tl.arange(0, BLOCK_E)
    # Edges sharing a token add into its one gradient entry: each token's sum is stored by its first edge.
    same = (token[:, None] == token[None, :]) & real[None, :]
    first = real & (tl.sum(tl.where(same & (re[None, :] < re[:, None]), 1, 0), 1) == 0)
    g = tl.load(grad_total_ptr + b * s_gt).to(tl.float64)
    beta = tl.zeros((BLOCK_N,), tl.float64)  # beta_{j+1}
    for t in range(slots):
        j = slots - 1 - t
        live, stop, p = _slot(logp_ptr, valid_ptr, s_pb, s_pa, s_vb, s_va, b, j, token, real, emask, end_answer)
        alpha = tl.load(alpha_ptr + (b * slots + j) * BLOCK_N + rn)
        ahead = tl.sum(tl.where(into, beta[None, :], 0.0), 1)  # beta_{j+1}[dst_e]
        d_edge = tl.where(live, tl.sum(tl.where(from_src, alpha[None, :], 0.0), 1) * ahead, 0.0) * g * p
        d_token = tl.sum(tl.where(same, d_edge[None, :], 0.0), 1)
        tl.store(grad_ptr + b * s_db + j * s_da + token, d_token, mask=first)
        d_stop = tl.where(live, tl.sum(tl.where(at_n, alpha, 0.0)) * g, 0.0) * stop
        tl.store(grad_ptr + b * s_db + j * s_da + end_answer, d_stop)
        back = tl.sum(tl.where(from_src, (p * ahead)[:, None], 0.0), 0)
        beta = tl.where(live, back + tl.where(at_n, stop, 0.0), 0.0)


def _launch(rows: int, lattice: AnswerLattice) -> dict:
    edges = lattice.token.shape[1]
    block_e = triton.next_power_of_2(edges)
    block_n = triton.next_power_of_2(lattice.max_length + 1)
    warps = max(1, min(8, block_e * block_n // 1024))
    return {"grid": (rows,), "edges": edges, "block_e": block_e, "block_n": block_n, "warps": warps}


class _ExpectedExactMatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logp: Tensor, valid: Tensor, lattice: AnswerLattice, record: bool) -> Tensor:
        """``record``: keep each slot's alpha for the backward (a graph will need it)."""
        rows, slots, _ = logp.shape
        launch = _launch(rows, lattice)
        total = torch.empty(rows, dtype=torch.float64, device=logp.device)
        alpha = torch.empty((rows, slots, launch["block_n"]) if record else (1,), dtype=torch.float64,
                            device=logp.device)
        _forward_kernel[launch["grid"]](
            logp, valid, lattice.src, lattice.dst, lattice.token, lattice.edge, lattice.length, total, alpha,
            slots, launch["edges"], lattice.end_answer, logp.stride(0), logp.stride(1), valid.stride(0),
            valid.stride(1), *_lattice_strides(lattice), RECORD=record, BLOCK_E=launch["block_e"],
            BLOCK_N=launch["block_n"], num_warps=launch["warps"])
        if record:
            ctx.save_for_backward(logp, valid, alpha)
            ctx.lattice = lattice
        return total

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_total: Tensor):
        logp, valid, alpha = ctx.saved_tensors
        lattice = ctx.lattice
        rows, slots, _ = logp.shape
        launch = _launch(rows, lattice)
        grad = torch.zeros_like(logp, memory_format=torch.contiguous_format)
        _backward_kernel[launch["grid"]](
            logp, valid, lattice.src, lattice.dst, lattice.token, lattice.edge, lattice.length, grad_total, alpha,
            grad, slots, launch["edges"], lattice.end_answer, logp.stride(0), logp.stride(1), valid.stride(0),
            valid.stride(1), *_lattice_strides(lattice), grad_total.stride(0), grad.stride(0), grad.stride(1),
            BLOCK_E=launch["block_e"], BLOCK_N=launch["block_n"], num_warps=launch["warps"])
        return grad, None, None, None


def _lattice_strides(lattice: AnswerLattice) -> tuple[int, int, int, int, int]:
    """src, dst and token share one layout (columns of the builder's table); edge and length have their own."""
    if not lattice.src.stride() == lattice.dst.stride() == lattice.token.stride():
        raise ValueError("lattice src, dst and token differ in layout")
    return (*lattice.src.stride(), *lattice.edge.stride(), lattice.length.stride(0))


def expected_exact_match(logp: Tensor, valid: Tensor, lattice: AnswerLattice) -> Tensor:
    """(B,) E[R | z]: the probability that tokens drawn independently from
    ``logp`` (B, A, V), the decoder's log softmax at each answer slot,
    spell exactly the gold answer and then ``</answer>`` within the row's
    ``valid`` (B, A) slots (a prefix of each row), in float64. On CUDA one
    kernel per direction (``_ExpectedExactMatch``); elsewhere ``reference``."""
    rows, slots, _ = logp.shape
    if valid.shape != (rows, slots):
        raise ValueError("valid marks the answer slots of logp")
    if not logp.is_cuda or rows == 0:
        return reference(logp, valid, lattice)
    if logp.stride(-1) != 1:
        logp = logp.contiguous()
    return _ExpectedExactMatch.apply(logp, valid, lattice, torch.is_grad_enabled() and logp.requires_grad)


def decoder_residual_map(decoder, alpha: float, generator: torch.Generator):
    """A rollout ``noise_map``: z = mu + alpha (c_v - E_p[c]), v ~ decoder(mu). State-dependent and among the likely
    tokens' prototypes, it vanishes where the decoder is sure."""
    def explore(kind, mu, scale, eps):
        p = decoder(mu).float().softmax(-1)
        v = torch.multinomial(p, 1, generator=generator)[:, 0]
        return mu + alpha * (decoder.prototypes[v] - p @ decoder.prototypes)

    return explore


def direct_q(mu: torch.Tensor, sigma: torch.Tensor, ro, decoder, lattice, recorded: bool = False) -> torch.Tensor:
    """(B,) q differentiable in the answer's (mu, sigma) at the rollout's own noise, every input to the replay held.
    ``recorded``: the rollout's residual z - mu held instead (a ``noise_map``'s, which isn't sigma eps), through mu only."""
    z = mu[:, ro.think:] + (ro.latents - ro.means if recorded else sigma[:, ro.think:] * ro.noise)
    if recorded and torch.is_grad_enabled() and float(((mu[:, ro.think:].detach() - ro.means) / sigma[:, ro.think:]
                                                        * ro.valid[..., None]).abs().max()) > .1:
        raise ValueError("the replayed answer means differ from the rollout's")
    if torch.is_grad_enabled():  # the update's; a no_grad reading after the step sits at moved weights
        # In noise scales: 15785 reached .017 with its mean replay gap at 5e-5; a wrong replay is of order 1.
        gap = float(((z.detach() - ro.latents) / sigma[:, ro.think:] * ro.valid[..., None]).abs().max())
        if gap > .1:
            raise ValueError(f"the replayed answer latents differ from the rollout's by {gap} noise scales")
    return expected_exact_match(decoder(z).float().log_softmax(-1), ro.valid, lattice)


def linear_credit(g: torch.Tensor, step: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B,) f_i = sum_t g_t . step_it: q's first order in row i's own noise steps ``step`` (B, A, k) = sigma eps, with
    g (B, A, k) from a rollout that row's noise did not touch. Each mean's expected f S_t is g_t: ``linear_control``."""
    return (g * step * valid[..., None]).sum((1, 2))


def linear_control(mu: torch.Tensor, g: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B,) sum_t g_t . mu_t, each mean at the row's own recorded inputs: with weight w, w (q - m - f) S + grad of
    w * this is unbiased for w grad E q, keeps the credit a slot has through later slots, and crosses no slot boundary."""
    return (g.detach() * mu * valid[..., None]).sum((1, 2))
