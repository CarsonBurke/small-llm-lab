"""Cross-entropy of a linear readout, ce_n = logsumexp_v(l_nv) - l_n,t_n with
l = x @ W.T + b, as fused deterministic Triton kernels that never form the
(N, V) logits.

The unfused form writes the logits, reads them for the log-softmax, writes
their gradient and reads it twice more for the two matmuls: for a 2048-way
vocabulary over 32k rows that is about a gigabyte of traffic per call, which
dominates the small (K = 64) matmuls. Here the forward keeps an online
logsumexp per row; the backward recomputes the logits tile by tile from the
saved logsumexp. dL/dx is reduced over the vocabulary inside each row
block's program; dL/dW and dL/db over fixed row splits whose partial sums are
added in a fixed order (no atomics). The dots run in TF32, as the unfused
matmuls do under ``allow_tf32``.

``linear_cross_entropy`` is the entry point (CUDA); ``reference`` is the
torch form it must match.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from pretraining.nanogpt_mini.triton_op_cache import key_compile_caches_on_source

# The cache key omits the op's Python body; key it on this file instead.
key_compile_caches_on_source(__name__, __file__)

BLOCK_R = 64
BLOCK_V = 64
NUM_WARPS = 4
# Row splits of the weight gradient: a function of the shape only, so the
# reduction order (and the result) is fixed.
TARGET_PROGRAMS = 512


@triton.jit
def _logits(x, w_ptr, b_ptr, cols, rk, n_vocab, dim):
    vmask = cols < n_vocab
    w = tl.load(w_ptr + cols[:, None] * dim + rk[None, :], mask=vmask[:, None] & (rk < dim)[None, :], other=0.0)
    b = tl.load(b_ptr + cols, mask=vmask, other=0.0)
    logits = tl.dot(x, tl.trans(w), input_precision="tf32") + b[None, :]
    return tl.where(vmask[None, :], logits, float("-inf")), w


@triton.jit
def _fwd(x_ptr, w_ptr, b_ptr, t_ptr, ce_ptr, lse_ptr, n_rows, n_vocab, dim, BLOCK_R: tl.constexpr,
         BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    rr = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rk = tl.arange(0, BLOCK_K)
    rmask = rr < n_rows
    x = tl.load(x_ptr + rr[:, None] * dim + rk[None, :], mask=rmask[:, None] & (rk < dim)[None, :], other=0.0)
    target = tl.load(t_ptr + rr, mask=rmask, other=0)
    m = tl.full((BLOCK_R,), float("-inf"), tl.float32)
    s = tl.zeros((BLOCK_R,), tl.float32)
    hit = tl.zeros((BLOCK_R,), tl.float32)
    for v0 in range(0, n_vocab, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        logits, _ = _logits(x, w_ptr, b_ptr, cols, rk, n_vocab, dim)
        new = tl.maximum(m, tl.max(logits, 1))
        s = s * tl.exp(m - new) + tl.sum(tl.exp(logits - new[:, None]), 1)
        m = new
        hit += tl.sum(tl.where(cols[None, :] == target[:, None], logits, 0.0), 1)
    lse = m + tl.log(s)
    tl.store(lse_ptr + rr, lse, mask=rmask)
    tl.store(ce_ptr + rr, lse - hit, mask=rmask)


@triton.jit
def _bwd_x(x_ptr, w_ptr, b_ptr, t_ptr, lse_ptr, g_ptr, dx_ptr, n_rows, n_vocab, dim, BLOCK_R: tl.constexpr,
           BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    rr = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rk = tl.arange(0, BLOCK_K)
    rmask = rr < n_rows
    xmask = rmask[:, None] & (rk < dim)[None, :]
    x = tl.load(x_ptr + rr[:, None] * dim + rk[None, :], mask=xmask, other=0.0)
    target = tl.load(t_ptr + rr, mask=rmask, other=0)
    lse = tl.load(lse_ptr + rr, mask=rmask, other=0.0)
    g = tl.load(g_ptr + rr, mask=rmask, other=0.0)
    dx = tl.zeros((BLOCK_R, BLOCK_K), tl.float32)
    for v0 in range(0, n_vocab, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        logits, w = _logits(x, w_ptr, b_ptr, cols, rk, n_vocab, dim)
        d = (tl.exp(logits - lse[:, None]) - (cols[None, :] == target[:, None]).to(tl.float32)) * g[:, None]
        dx = tl.dot(d, w, dx, input_precision="tf32")
    tl.store(dx_ptr + rr[:, None] * dim + rk[None, :], dx, mask=xmask)


@triton.jit
def _bwd_w(x_ptr, w_ptr, b_ptr, t_ptr, lse_ptr, g_ptr, dw_ptr, db_ptr, n_rows, n_vocab, dim, rows_per_split,
           BLOCK_R: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    vb, split = tl.program_id(0), tl.program_id(1)
    cols = vb * BLOCK_V + tl.arange(0, BLOCK_V)
    rk = tl.arange(0, BLOCK_K)
    dw = tl.zeros((BLOCK_V, BLOCK_K), tl.float32)
    db = tl.zeros((BLOCK_V,), tl.float32)
    start = split * rows_per_split
    end = tl.minimum(start + rows_per_split, n_rows)
    for r0 in range(start, end, BLOCK_R):
        rr = r0 + tl.arange(0, BLOCK_R)
        rmask = rr < end
        x = tl.load(x_ptr + rr[:, None] * dim + rk[None, :], mask=rmask[:, None] & (rk < dim)[None, :], other=0.0)
        target = tl.load(t_ptr + rr, mask=rmask, other=0)
        lse = tl.load(lse_ptr + rr, mask=rmask, other=0.0)
        g = tl.load(g_ptr + rr, mask=rmask, other=0.0)
        logits, _ = _logits(x, w_ptr, b_ptr, cols, rk, n_vocab, dim)
        d = (tl.exp(logits - lse[:, None]) - (cols[None, :] == target[:, None]).to(tl.float32)) * g[:, None]
        d = tl.where(rmask[:, None], d, 0.0)
        dw = tl.dot(tl.trans(d), x, dw, input_precision="tf32")
        db += tl.sum(d, 0)
    vmask = cols < n_vocab
    out = (split * n_vocab + cols)
    tl.store(dw_ptr + out[:, None] * dim + rk[None, :], dw, mask=vmask[:, None] & (rk < dim)[None, :])
    tl.store(db_ptr + out, db, mask=vmask)


def _block_k(dim: int) -> int:
    return max(16, triton.next_power_of_2(dim))


@triton_op("latent_jepa::linear_ce", mutates_args={})
def _linear_ce(x: Tensor, weight: Tensor, bias: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """(ce, lse), each (N,): x (N, K), weight (V, K), bias (V,) fp32; target (N,)."""
    n, dim = x.shape
    ce = torch.empty(n, device=x.device, dtype=torch.float32)
    lse = torch.empty_like(ce)
    wrap_triton(_fwd)[(triton.cdiv(n, BLOCK_R),)](x, weight, bias, target, ce, lse, n, weight.shape[0], dim,
                                                  BLOCK_R=BLOCK_R, BLOCK_V=BLOCK_V, BLOCK_K=_block_k(dim),
                                                  num_warps=NUM_WARPS)
    return ce, lse


@triton_op("latent_jepa::linear_ce_backward", mutates_args={})
def _linear_ce_backward(x: Tensor, weight: Tensor, bias: Tensor, target: Tensor, lse: Tensor, grad: Tensor,
                        need_x: bool, need_weight: bool) -> tuple[Tensor, Tensor, Tensor]:
    """(dx, dweight, dbias); a gradient that is not needed comes back empty."""
    n, dim = x.shape
    vocab = weight.shape[0]
    grad = grad.contiguous()
    kw = dict(BLOCK_R=BLOCK_R, BLOCK_V=BLOCK_V, BLOCK_K=_block_k(dim), num_warps=NUM_WARPS)
    dx = torch.empty_like(x) if need_x else x.new_empty(0)
    if need_x:
        wrap_triton(_bwd_x)[(triton.cdiv(n, BLOCK_R),)](x, weight, bias, target, lse, grad, dx, n, vocab, dim, **kw)
    if not need_weight:
        return dx, weight.new_empty(0), bias.new_empty(0)
    blocks = triton.cdiv(vocab, BLOCK_V)
    splits = max(1, min(triton.cdiv(n, BLOCK_R), TARGET_PROGRAMS // blocks))
    rows = triton.cdiv(triton.cdiv(n, splits), BLOCK_R) * BLOCK_R
    splits = triton.cdiv(n, rows)
    dw = torch.empty(splits, vocab, dim, device=x.device, dtype=torch.float32)
    db = torch.empty(splits, vocab, device=x.device, dtype=torch.float32)
    wrap_triton(_bwd_w)[(blocks, splits)](x, weight, bias, target, lse, grad, dw, db, n, vocab, dim, rows, **kw)
    return dx, dw.sum(0), db.sum(0)  # fixed-order reductions over the splits


def _setup(ctx, inputs, output):
    x, weight, bias, target = inputs
    ctx.save_for_backward(x, weight, bias, target, output[1])


def _backward(ctx, grad_ce, grad_lse):
    x, weight, bias, target, lse = ctx.saved_tensors
    need_x, need_w, need_b = ctx.needs_input_grad[:3]
    dx, dw, db = _linear_ce_backward(x, weight, bias, target, lse, grad_ce, need_x, need_w or need_b)
    return dx if need_x else None, dw if need_w else None, db if need_b else None, None


_linear_ce.register_autograd(_backward, setup_context=_setup)


def linear_cross_entropy(x: Tensor, weight: Tensor, bias: Tensor, target: Tensor) -> Tensor:
    """Per-row cross-entropy (N,) of logits x @ weight.T + bias against
    ``target``, in fp32: x (..., K) -> (...)."""
    shape = x.shape[:-1]
    ce, _ = _linear_ce(x.reshape(-1, x.shape[-1]).float().contiguous(), weight.float().contiguous(),
                       bias.float().contiguous(), target.reshape(-1).contiguous())
    return ce.view(shape)


def reference(x: Tensor, weight: Tensor, bias: Tensor, target: Tensor) -> Tensor:
    logits = x.float() @ weight.float().T + bias.float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none").view(
        x.shape[:-1])
