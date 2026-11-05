"""The embedding table's gradient, sum_n [index_n = v] grad_n, as a
deterministic Triton kernel.

Sorting the indices turns the one-hot matrix into a staircase: vocabulary id
v owns the contiguous run of sorted positions holding v. Each program takes a
block of ``BLOCK_V`` ids and a fixed segment of their sorted run, and forms
its share of the product hot @ grad on that segment alone with fp32 dots
(the one-hot entries are exact), so the work is O(N D) rather than the dense
product's O(V N D). A block whose run is longer than ``SEGMENT`` positions
(PAD, frequent bytes) is split over several programs; their partial sums are
then added in segment order. Nothing is accumulated atomically, so the
result is deterministic. All shapes are static (the program count is an
upper bound), so the op traces under torch.compile.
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

BLOCK_V = 16
BLOCK_N = 64
SEGMENT = 2048


@triton.jit
def _segment_sums(sorted_ptr, perm_ptr, grad_ptr, part_ptr, block_ptr, lo_ptr, hi_ptr, dim,
                  BLOCK_V: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    p, db = tl.program_id(0), tl.program_id(1)
    block = tl.load(block_ptr + p)
    lo, hi = tl.load(lo_ptr + p), tl.load(hi_ptr + p)
    ids = block * BLOCK_V + tl.arange(0, BLOCK_V)
    rd = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = rd < dim
    acc = tl.zeros((BLOCK_V, BLOCK_D), tl.float32)
    for start in range(lo, hi, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        nmask = rn < hi
        index = tl.load(sorted_ptr + rn, mask=nmask, other=-1)
        rows = tl.load(perm_ptr + rn, mask=nmask, other=0)
        g = tl.load(grad_ptr + rows[:, None] * dim + rd[None, :], mask=nmask[:, None] & dmask[None, :], other=0.0)
        hot = (index[None, :] == ids[:, None]).to(tl.float32)
        acc = tl.dot(hot, g, acc, input_precision="ieee")
    out = part_ptr + (p * BLOCK_V + tl.arange(0, BLOCK_V))[:, None] * dim + rd[None, :]
    tl.store(out, acc, mask=dmask[None, :])


@triton.jit
def _block_sums(part_ptr, first_ptr, out_ptr, dim, BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr):
    block, db = tl.program_id(0), tl.program_id(1)
    rd = db * BLOCK_D + tl.arange(0, BLOCK_D)
    offs = tl.arange(0, BLOCK_V)[:, None] * dim + rd[None, :]
    mask = (rd < dim)[None, :]
    acc = tl.zeros((BLOCK_V, BLOCK_D), tl.float32)
    for p in range(tl.load(first_ptr + block), tl.load(first_ptr + block + 1)):
        acc += tl.load(part_ptr + p * BLOCK_V * dim + offs, mask=mask, other=0.0)
    tl.store(out_ptr + block * BLOCK_V * dim + offs, acc, mask=mask)


@triton_op("latent_jepa::lookup_backward", mutates_args={})
def lookup_backward(index: Tensor, grad: Tensor, rows: int) -> Tensor:
    """(rows, D) fp32: sum of grad's rows (N, D) per ``index`` (N,) value."""
    grad = grad.float().contiguous()
    n, dim = grad.shape
    blocks = triton.cdiv(rows, BLOCK_V)
    ordered, perm = torch.sort(index, stable=True)
    # Each block's run of sorted positions, cut into SEGMENT-long pieces (at
    # least one, so every block is written).
    bounds = torch.searchsorted(ordered, torch.arange(blocks + 1, device=index.device) * BLOCK_V)
    lo, hi = bounds[:-1], bounds[1:]
    pieces = ((hi - lo + SEGMENT - 1) // SEGMENT).clamp(min=1)
    first = torch.cat([pieces.new_zeros(1), pieces.cumsum(0)])
    programs = triton.cdiv(n, SEGMENT) + blocks  # >= first[-1]
    p = torch.arange(programs, device=index.device)
    owner = (torch.searchsorted(first, p, right=True) - 1).clamp(max=blocks - 1)
    seg_lo = lo[owner] + (p - first[owner]) * SEGMENT
    seg_hi = torch.minimum(seg_lo + SEGMENT, hi[owner])
    unused = p >= first[-1]
    seg_lo, seg_hi = seg_lo.masked_fill(unused, 0), seg_hi.masked_fill(unused, 0)
    block_d = triton.next_power_of_2(min(dim, 128))
    partial = torch.empty(programs, BLOCK_V, dim, device=grad.device, dtype=torch.float32)
    d_blocks = triton.cdiv(dim, block_d)
    wrap_triton(_segment_sums)[(programs, d_blocks)](ordered, perm, grad, partial, owner, seg_lo, seg_hi, dim,
                                                     BLOCK_V=BLOCK_V, BLOCK_N=BLOCK_N, BLOCK_D=block_d)
    out = torch.empty(blocks * BLOCK_V, dim, device=grad.device, dtype=torch.float32)
    wrap_triton(_block_sums)[(blocks, d_blocks)](partial, first, out, dim, BLOCK_V=BLOCK_V, BLOCK_D=block_d)
    return out[:rows]
