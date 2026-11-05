"""SIGReg's Epps-Pulley sketch as fused, deterministic Triton kernels.

For projected samples p (G populations, N rows, M projections) with row
weights w, the sketch is the weighted empirical characteristic function on
a uniform knot grid t_j = j * dt, j < K:

    real[g, m, j] = sum_n w[g, n] cos(t_j p[g, n, m])
    imag[g, m, j] = sum_n w[g, n] sin(t_j p[g, n, m])

Because the knots are uniform, cos(t_j p) and sin(t_j p) follow from
cos(dt p) and sin(dt p) by angle addition: one transcendental pair per
(row, projection) instead of one per knot, and the (G, N, M, K) tensor is
never formed. Each thread owns one projection column and walks a fixed
split of the rows with its 2K sums in registers; the splits' partial sums
are added in a fixed order, so the result is deterministic (no atomics).
The backward kernel forms dL/dp the same way from dL/dreal and dL/dimag.

``sketch`` is the CUDA op; ``reference_sketch`` is the plain torch form it
must match (CPU, and the parity tests).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from pretraining.nanogpt_mini.triton_op_cache import key_compile_caches_on_source

# The cache key omits the op's Python body; key it on this file instead.
key_compile_caches_on_source(__name__, __file__)

BLOCK_M = 128
NUM_WARPS = 4
# Row splits per (population, column block): enough programs to fill the
# device, few enough that the forward's partial sums stay small. A function
# of the shape only, so the reduction order (and the result) is fixed.
TARGET_PROGRAMS = 1024


@triton.jit
def _sketch_fwd(p_ptr, w_ptr, out_ptr, n_rows, n_proj, rows_per_split, dt, KNOTS: tl.constexpr,
                BLOCK_M: tl.constexpr):
    # One thread per projection column, walking a split of the rows. The
    # 2K running sums live in registers, so rows are reduced in-thread with
    # no cross-thread traffic; w rides on the recurrence (it is linear).
    mb, split, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # torch.compile passes a Python float as fp64; fp64 sin/cos would run at
    # a fraction of fp32's throughput.
    dt = dt.to(tl.float32)
    rm = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = rm < n_proj
    zero = tl.zeros((BLOCK_M,), tl.float32)
    acc_c = (zero,) * KNOTS
    acc_s = (zero,) * KNOTS
    start = split * rows_per_split
    end = tl.minimum(start + rows_per_split, n_rows)
    p_cols = p_ptr + g.to(tl.int64) * n_rows * n_proj + rm
    for n in range(start, end):
        p = tl.load(p_cols + n.to(tl.int64) * n_proj, mask=mmask, other=0.0).to(tl.float32)
        c = zero + tl.load(w_ptr + g * n_rows + n)
        s = zero
        c1, s1 = tl.cos(p * dt), tl.sin(p * dt)
        next_c = ()
        next_s = ()
        for j in tl.static_range(KNOTS):
            next_c = next_c + (acc_c[j] + c, )
            next_s = next_s + (acc_s[j] + s, )
            c, s = c * c1 - s * s1, s * c1 + c * s1
        acc_c, acc_s = next_c, next_s
    # out: (G, splits, 2, KNOTS, M)
    base = out_ptr + ((g * tl.num_programs(1) + split) * 2 * KNOTS) * n_proj + rm
    for j in tl.static_range(KNOTS):
        tl.store(base + j * n_proj, acc_c[j], mask=mmask)
        tl.store(base + (KNOTS + j) * n_proj, acc_s[j], mask=mmask)


@triton.jit
def _sketch_bwd(p_ptr, w_ptr, gr_ptr, gi_ptr, dp_ptr, n_rows, n_proj, rows_per_split, dt, KNOTS: tl.constexpr,
                BLOCK_M: tl.constexpr):
    # dL/dp = w * sum_j t_j (gi_j cos(t_j p) - gr_j sin(t_j p)); the column's
    # t_j-scaled gradients are loaded once and held in registers.
    mb, split, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dt = dt.to(tl.float32)  # as in the forward
    rm = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = rm < n_proj
    # gr, gi: (G, M, KNOTS)
    gbase = g * n_proj * KNOTS + rm * KNOTS
    a = ()
    b = ()
    for j in tl.static_range(1, KNOTS):  # t_0 = 0: the first knot has no slope
        a = a + ((j * dt) * tl.load(gi_ptr + gbase + j, mask=mmask, other=0.0), )
        b = b + ((j * dt) * tl.load(gr_ptr + gbase + j, mask=mmask, other=0.0), )
    start = split * rows_per_split
    end = tl.minimum(start + rows_per_split, n_rows)
    offs = g.to(tl.int64) * n_rows * n_proj + rm
    for n in range(start, end):
        row = offs + n.to(tl.int64) * n_proj
        p = tl.load(p_ptr + row, mask=mmask, other=0.0).to(tl.float32)
        c1, s1 = tl.cos(p * dt), tl.sin(p * dt)
        c, s = c1, s1
        acc = a[0] * c - b[0] * s
        for j in tl.static_range(1, KNOTS - 1):
            c, s = c * c1 - s * s1, s * c1 + c * s1
            acc += a[j] * c - b[j] * s
        dp = acc * tl.load(w_ptr + g * n_rows + n)
        tl.store(dp_ptr + row, dp.to(dp_ptr.dtype.element_ty), mask=mmask)


def _launch(g: int, n: int, m: int):
    """(grid, rows per split)."""
    blocks = triton.cdiv(m, BLOCK_M)
    rows = triton.cdiv(n, max(1, min(n, TARGET_PROGRAMS // (blocks * g))))
    return (blocks, triton.cdiv(n, rows), g), rows


@triton_op("latent_jepa::sketch", mutates_args={})
def sketch(p: Tensor, w: Tensor, dt: float, knots: int) -> tuple[Tensor, Tensor]:
    """(real, imag), each (G, M, K) fp32: p (G, N, M) fp32 or bf16 (the
    kernels compute in fp32), w (G, N) fp32; any strides (the kernels read
    them contiguous)."""
    if w.dtype != torch.float32 or p.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("sketch takes fp32 or bf16 projections and fp32 weights")
    p, w = p.contiguous(), w.contiguous()
    g, n, m = p.shape
    grid, rows = _launch(g, n, m)
    out =torch.empty(g, grid[1], 2, knots, m, device=p.device, dtype=torch.float32)
    wrap_triton(_sketch_fwd)[grid](p, w, out, n, m, rows, dt, KNOTS=knots, BLOCK_M=BLOCK_M, num_warps=NUM_WARPS)
    total = out.sum(1)  # (G, 2, K, M), a fixed-order reduction
    return total[:, 0].transpose(1, 2).contiguous(), total[:, 1].transpose(1, 2).contiguous()


@triton_op("latent_jepa::sketch_backward", mutates_args={})
def sketch_backward(p: Tensor, w: Tensor, grad_real: Tensor, grad_imag: Tensor, dt: float, knots: int) -> Tensor:
    """dL/dp, in p's dtype."""
    p, w = p.contiguous(), w.contiguous()
    g, n, m = p.shape
    grid, rows = _launch(g, n, m)
    dp = torch.empty_like(p)
    wrap_triton(_sketch_bwd)[grid](p, w, grad_real.contiguous(), grad_imag.contiguous(), dp, n, m, rows, dt,
                                   KNOTS=knots, BLOCK_M=BLOCK_M, num_warps=NUM_WARPS)
    return dp


def _setup(ctx, inputs, output):
    p, w, dt, knots = inputs
    ctx.save_for_backward(p, w)
    ctx.dt, ctx.knots = dt, knots


def _backward(ctx, grad_real, grad_imag):
    p, w = ctx.saved_tensors
    return sketch_backward(p, w, grad_real, grad_imag, ctx.dt, ctx.knots), None, None, None


sketch.register_autograd(_backward, setup_context=_setup)


def reference_sketch(p: Tensor, w: Tensor, dt: float, knots: int, chunk: int = 8192) -> tuple[Tensor, Tensor]:
    """The same sketch in plain torch, rows in chunks (eager evaluation would
    otherwise form the (G, N, M, K) tensor)."""
    grid = torch.arange(knots, device=p.device, dtype=torch.float32) * dt
    real = imag = 0.0
    for lo in range(0, p.shape[1], chunk):
        x = p[:, lo : lo + chunk].float().unsqueeze(-1) * grid  # (G, chunk, M, K)
        wb = w[:, lo : lo + chunk, None, None]
        real = real + (x.cos() * wb).sum(1)
        imag = imag + (x.sin() * wb).sum(1)
    return real, imag
