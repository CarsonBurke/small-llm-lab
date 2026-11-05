"""Neural blocks shared by the pretraining families.

Ported from the token trainer so init and numerics match the measured KDA8
base (`nanogpt_mini_gpt2vocab_kda_3to1_pm_train.py`). State-dict names here are
checkpoint invariants of every family built from them.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
)

# fla dispatches the KDA chunked backward to its TileLang backend by default;
# here TileLang's vendored TVM and the standalone tvm_ffi both register
# ``__ffi_repr__`` for one type index, so the first backward raises and the
# process then hangs on exit (see postraining/kda_backbone.py). fla caches
# the capability check when its KDA backends are imported, so pin the Triton
# reference backward before that import and verify it took.
os.environ.setdefault("FLA_TILELANG", "0")

try:
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.backends.tilelang import KDATileLangBackend
except ImportError as exc:  # pragma: no cover - environment contract
    raise RuntimeError("pretraining.engine.layers requires fla-core==0.5.2") from exc

if KDATileLangBackend.can_use():
    raise RuntimeError(
        "fla resolved the TileLang KDA backend, whose backward cannot run here; "
        f"FLA_TILELANG must be 0 before fla is first imported (it is {os.environ.get('FLA_TILELANG')!r})"
    )

BYTE_EOT = 256
BYTE_VOCAB = 257  # 256 byte values plus end-of-text
SOFTCAP = 15.0


def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return (norm(x.float()) * self.gains).type_as(x)


class Linear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        bias = None if self.bias is None else self.bias.type_as(x)
        return F.linear(x, self.weight.type_as(x), bias)


class Rotary(nn.Module):
    """Half-truncate RoPE, as in the token trainer."""

    def __init__(self, dim: int):
        super().__init__()
        freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer(
            "angular_freq", torch.cat([freq, freq.new_zeros(dim // 4)]), persistent=False
        )

    def forward(self, x_bthd: Tensor) -> Tensor:
        pos = torch.arange(x_bthd.size(1), dtype=torch.float32, device=x_bthd.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_bthd.float().chunk(2, dim=-1)
        return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), 3).type_as(x_bthd)


class ReluSquaredMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc = Linear(dim, hidden)
        self.proj = Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.fc(x).relu().square())


def softcap(logits: Tensor) -> Tensor:
    return SOFTCAP * logits * (logits.square() + SOFTCAP**2).rsqrt()


class KimiDeltaAttention(nn.Module):
    """KDA via FLA's chunk kernel; identical to the token trainer's module."""

    def __init__(self, dim: int, head_dim: int, num_heads: int, conv_size: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.projection_size = num_heads * head_dim
        self.q_proj = Linear(dim, self.projection_size, bias=False)
        self.k_proj = Linear(dim, self.projection_size, bias=False)
        self.v_proj = Linear(dim, self.projection_size, bias=False)
        self.q_conv1d, self.k_conv1d, self.v_conv1d = (
            ShortConvolution(
                hidden_size=self.projection_size,
                kernel_size=conv_size,
                bias=False,
                activation="silu",
            )
            for _ in range(3)
        )
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.f_a_proj = Linear(dim, head_dim, bias=False)
        self.f_b_proj = Linear(head_dim, self.projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(self.projection_size, dtype=torch.float32))
        self.b_proj = Linear(dim, num_heads, bias=False)
        self.g_a_proj = Linear(dim, head_dim, bias=False)
        self.g_b_proj = Linear(head_dim, self.projection_size, bias=False)
        self.o_norm = FusedRMSNormGated(head_dim, eps=1e-6, activation="sigmoid")
        self.o_proj = Linear(self.projection_size, dim, bias=False)

    # FLA primitives graph-break under torch.compile; one eager region per
    # module avoids re-entering compiled code around every primitive.
    @torch.compiler.disable
    def forward(self, x: Tensor) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        q, _ = self.q_conv1d(x=self.q_proj(x), output_final_state=False)
        k, _ = self.k_conv1d(x=self.k_proj(x), output_final_state=False)
        v, _ = self.v_conv1d(x=self.v_proj(x), output_final_state=False)
        y, _ = chunk_kda(
            q=q.view(shape),
            k=k.view(shape),
            v=v.view(shape),
            g=self.f_b_proj(self.f_a_proj(x)).view(shape),
            beta=self.b_proj(x).float(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            state_v_first=True,
            disable_recompute=True,
        )
        gate = self.g_b_proj(self.g_a_proj(x)).view(shape)
        return self.o_proj(self.o_norm(y, gate).reshape(B, T, self.projection_size))


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, nope: bool):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.q = Linear(dim, dim)
        self.k = Linear(dim, dim)
        self.v = Linear(dim, dim)
        self.proj = Linear(dim, dim)
        self.rotary = None if nope else Rotary(head_dim)

    def forward(self, x: Tensor) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        q, k = norm(self.q(x).view(shape)), norm(self.k(x).view(shape))
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            self.v(x).view(shape).transpose(1, 2),
            scale=0.12,
            is_causal=True,
        )
        return self.proj(y.transpose(1, 2).reshape(B, T, -1))


def sliding_window_mask(seq_len: int, window: int, device) -> BlockMask:
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx < window)

    return create_block_mask(mask_mod, None, None, seq_len, seq_len, device=device)


# Flex tiles for the local layers: on the RTX 5090 at 2 heads x 128, window
# 1024, 24 x 8192 bytes, fwd+bwd is 6.40 ms against 7.40 ms with the
# defaults (identical gradients).
LOCAL_FLEX_OPTIONS = dict(BLOCK_M1=64, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=64, num_warps=8, num_stages=2)


class LocalAttention(nn.Module):
    """Causal sliding-window attention over bytes (RoPE, QK-norm)."""

    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.q = Linear(dim, dim)
        self.k = Linear(dim, dim)
        self.v = Linear(dim, dim)
        self.proj = Linear(dim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor, block_mask: BlockMask) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(shape)
        # rms_norm runs in float32 under autocast; flex_attention's backward
        # needs q, k and v in one dtype.
        q = self.rotary(norm(self.q(x).view(shape))).type_as(v)
        k = self.rotary(norm(self.k(x).view(shape))).type_as(v)
        y = flex_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            block_mask=block_mask,
            scale=0.12,
            kernel_options=LOCAL_FLEX_OPTIONS,
        )
        return self.proj(y.transpose(1, 2).reshape(B, T, -1))


def hashed_ngram_ids(x: Tensor, orders: tuple[int, ...], buckets: int) -> Tensor:
    """Causal hashed n-gram ids ``(len(orders), B, T)``, offset per order.

    The n-gram for position ``t`` is ``x[t-n+1 .. t]``; positions before the
    row start read a pad symbol, so the ids depend only on bytes ``<= t``
    inside the row.
    """
    x = x.long()
    pad = torch.full_like(x[:, :1], BYTE_VOCAB)
    ids = []
    h = torch.zeros_like(x)
    max_order = max(orders)
    shifted = x
    for i in range(max_order):
        if i:
            shifted = torch.cat([pad.expand(-1, i), x[:, :-i]], dim=1)
        # FNV-style multiply-xor; int64 wraparound is intended.
        h = (h * 0x100000001B3) ^ (shifted + 1)
        n = i + 1
        if n in orders:
            mixed = h ^ (h >> 29)
            mixed = mixed * 0x5BD1E995
            ids.append(torch.remainder(mixed ^ (mixed >> 32), buckets) + len(ids) * buckets)
    return torch.stack(ids)


# --------------------------------------------------------------------------
# Initialization (mirrors `initialize_model` in the token trainer)
# --------------------------------------------------------------------------


# Hashes of the bytes since a chunk ended, for hashed string memories.
PREFIX_BASE = 0x100000001B3  # odd, so invertible mod 2**64


def signed64(v: int) -> int:
    v %= 1 << 64
    return v - (1 << 64) if v >= 1 << 63 else v


def prefix_powers(length: int, device) -> Tensor:
    """``(2, length)`` int64: ``PREFIX_BASE ** t`` and its inverse mod 2**64."""
    inverse = pow(PREFIX_BASE, -1, 1 << 64)
    pw, ipw, a, b = [], [], 1, 1
    for _ in range(length):
        pw.append(signed64(a))
        ipw.append(signed64(b))
        a, b = a * PREFIX_BASE % (1 << 64), b * inverse % (1 << 64)
    return torch.tensor([pw, ipw], dtype=torch.long, device=device)


def mix64(h: Tensor) -> Tensor:
    """Finalizer of the int64 block hashes (wraparound intended)."""
    h = h ^ (h >> 29)
    h = h * 0x5BD1E995
    return h ^ (h >> 32)


def hash_bucket(h: Tensor, bits: int) -> Tensor:
    """Table row in ``[1, 2**bits]`` of a 64-bit hash (row 0 is the empty string)."""
    return torch.remainder(h, 1 << bits) + 1


def last_end_index(ends: Tensor) -> Tensor:
    """Position of the newest end at or before each byte, -1 before the first."""
    t = torch.arange(ends.size(1), device=ends.device)
    return torch.where(ends, t, -1).cummax(1).values


def block_prefix_hash(x: Tensor, ends: Tensor, powers: Tensor) -> Tensor:
    """64-bit hash of the block string so far at each byte.

    At byte ``t`` the string is ``x[s .. t]``, where ``s`` follows the last
    patch end strictly before ``t``: the completed block's string at an end,
    otherwise the current block's prefix. The polynomial hash
    ``sum_i (x_i + 1) P**(t - i)`` mod 2**64 is a difference of prefix sums
    of ``(x_i + 1) P**-i``, so any block length costs O(1) passes, and equal
    strings get equal hashes wherever they sit (int64 wraparound is
    intended). Causal: it reads bytes and ends ``<= t``.
    """
    T = x.size(1)
    pw, ipw = powers[0, :T], powers[1, :T]
    prefix = torch.cumsum((x.long() + 1) * ipw, dim=1)
    last_end = last_end_index(ends)
    before = torch.cat([torch.full_like(last_end[:, :1], -1), last_end[:, :-1]], dim=1)
    base = torch.where(before >= 0, torch.gather(prefix, 1, before.clamp(min=0)), 0)
    return mix64((prefix - base) * pw)


def normal_init(weight: Tensor) -> None:
    weight.normal_(std=0.33**0.5 / weight.size(-1) ** 0.5)


def zero_init(linear: nn.Linear) -> None:
    linear.weight.zero_()
    if linear.bias is not None:
        linear.bias.zero_()


@torch.no_grad()
def initialize_blocks(model: nn.Module) -> None:
    """Initialize every shared block in ``model``, in module order."""
    for module in model.modules():
        if isinstance(module, KimiDeltaAttention):
            for linear in (
                module.q_proj,
                module.k_proj,
                module.v_proj,
                module.f_a_proj,
                module.f_b_proj,
                module.b_proj,
                module.g_a_proj,
                module.g_b_proj,
            ):
                normal_init(linear.weight)
            # Identity causal convolution preserves the current-token projection.
            for conv in (module.q_conv1d, module.k_conv1d, module.v_conv1d):
                conv.weight.zero_()
                conv.weight[:, 0, -1] = 1
            module.A_log.zero_()
            log_dt = torch.empty_like(module.dt_bias).uniform_(math.log(0.001), math.log(0.1))
            dt = log_dt.exp().clamp(min=1e-4)
            module.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            module.o_norm.weight.fill_(1)
            zero_init(module.o_proj)
        elif isinstance(module, (CausalSelfAttention, LocalAttention)):
            for linear in (module.q, module.k, module.v):
                normal_init(linear.weight)
                linear.bias.zero_()
            zero_init(module.proj)
        elif isinstance(module, ReluSquaredMLP):
            normal_init(module.fc.weight)
            module.fc.bias.zero_()
            zero_init(module.proj)
        elif isinstance(module, RMSNorm):
            module.gains.fill_(1)


def poison_parameters(model: nn.Module) -> None:
    """NaN-fill before initialization, so `require_initialized` catches any
    parameter an initializer forgot."""
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(float("nan"))


def require_initialized(model: nn.Module) -> None:
    bad = [name for name, p in model.named_parameters() if not p.isfinite().all()]
    if bad:
        raise RuntimeError(f"uninitialized parameters: {bad}")
