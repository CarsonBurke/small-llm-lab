"""Causal HiT-HNet (hnet3): rotary soft-chunk pooling, packed cu_seqlens trunk,
FiLM decoder, and boundary-invariant Engram + Trie lexical readout.

Synthesizes:
* Cartesia "From Tokens to Bytes" I & II (H-Net v2): non-lazy end-of-chunk
  boundaries, unforced byte 0 (`first="start"`), matched params & FLOPs,
  multi-stage hierarchy.
* HiT (arXiv:2611.22962): differentiable soft-to-hard group pooling causalized
  into an O(L) complex-rotary scan, batch-wide compression budget (upgraded
  with a deadband), and projected encoder skips.
* H-Net++ (arXiv:2508.05628): multi-timescale conditioning, annealed early
  routing exploration, and staged inner-stage warmup.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from pretraining.engine.layers import (
    BYTE_EOT,
    BYTE_VOCAB,
    LOCAL_FLEX_OPTIONS,
    CausalSelfAttention,
    KimiDeltaAttention,
    Linear,
    LocalAttention,
    ReluSquaredMLP,
    RMSNorm,
    Rotary,
    block_prefix_hash,
    chunk_kda,
    hash_bucket,
    hashed_ngram_ids,
    initialize_blocks,
    norm,
    normal_init,
    poison_parameters,
    prefix_powers,
    require_initialized,
    sliding_window_mask,
    softcap,
    zero_init,
)
from pretraining.hnet3.memory import ProductKeyMemory
from pretraining.hnet3.scan import causal_rotary_pool, make_chunk_rotary_freqs, segment_reset_ema
from pretraining.hnet3.voi import VoIRegressor, compute_causal_dt, sample_disjoint_probes, sample_disjoint_shift_probes
from pretraining.nextlat import NextLatDynamicsModel

# 256 UTF-8 bytes + EOT (256) + 7 reserved control/alignment slots (257..263)
# for future SFT/VAPO special atoms (<think>, </think>, <answer>, </answer>).
EMBED_VOCAB = 264

CONFIDENCES = ("none", "ste", "direct")
LR_MODES = ("uniform", "batch_only")
ATTN_BACKENDS = ("flex", "fa4")
RATIO_MODES = ("deadband", "lagrangian", "cap", "rd_ramp", "rd_after_warmup")
VOI_MODES = ("none", "nextlat", "regress")
PKM_PLACEMENTS = ("post", "mid", "both")
PKM_OPT_MODES = ("legacy", "v8")
CALIBRATION_STATES = 4096
ROUTER_LOGIT_STD = 1.5
RECOMPILE_LIMIT = 4096
_LAYOUT = re.compile(r"([kKaAtT])(\d+)")


def parse_layout(spec: str) -> tuple[tuple[str, bool], ...]:
    if _LAYOUT.sub("", spec):
        raise ValueError(f"bad layout {spec!r}: expected repeated <mixer><count> with mixer in kKaAtT")
    return tuple((m.lower(), m.isupper()) for m, n in _LAYOUT.findall(spec) for _ in range(int(n)))


@dataclass(frozen=True)
class StackConfig:
    dim: int
    head_dim: int = 128
    kda_heads: int = 2
    mlp_hidden: int = 0  # 0 means 4 * dim
    window: int = 512
    nope: bool = True

    def __post_init__(self):
        if self.dim % self.head_dim:
            raise ValueError(f"dim {self.dim} must be a multiple of head_dim {self.head_dim}")


@dataclass(frozen=True)
class StageConfig:
    dim: int
    encoder: str
    decoder: str
    target: float  # nominal elements of this stage per chunk
    kda_heads: int = 2
    encoder_window: int = 256
    decoder_window: int = 512

    @property
    def encoder_stack(self) -> StackConfig:
        return StackConfig(self.dim, kda_heads=self.kda_heads, window=self.encoder_window)

    @property
    def decoder_stack(self) -> StackConfig:
        return StackConfig(self.dim, kda_heads=self.kda_heads, window=self.decoder_window)


@dataclass(frozen=True)
class MainConfig:
    dim: int = 512
    layout: str = "k3T1k3T1"
    kda_heads: int = 3
    mlp_hidden: int = 2070

    @property
    def stack(self) -> StackConfig:
        return StackConfig(self.dim, kda_heads=self.kda_heads, mlp_hidden=self.mlp_hidden)


@dataclass(frozen=True)
class HNet3Config:
    stages: tuple[StageConfig, ...]
    main: MainConfig = field(default_factory=MainConfig)
    seq_len: int = 8192
    # Router settings
    logit_cap: float = 6.0
    confidence: str = "none"  # "none" (default: unbiased rotary pool + EMA), "ste", "direct"
    # Compression budget objective:
    # - "deadband": HiT batch-wide equality target with zero-grad deadband around 1/target
    # - "lagrangian": pure Rate-Distortion (D + rate_lambda * E[p]), NO target N!
    # - "cap": inequality-constrained budget (pays only when mean hard rate > 1/target)
    ratio_mode: str = "deadband"
    ratio_weight: float = 0.5
    ratio_deadband: float = 0.015
    rate_lambda: float = 0.0
    # Homotopy schedule for principled target-free RD modes:
    # - "rd_ramp": lambda=0 for progress < rd_warmup_frac, linear ramp -> rate_lambda over rd_ramp_frac
    # - "rd_after_warmup": deadband target only for progress < rd_warmup_frac while trunk wakes up,
    #   then switches permanently to pure rate_lambda * E[p] (no target N!)
    rd_warmup_frac: float = 0.05
    rd_ramp_frac: float = 0.10
    max_chunk_fraction: float = 0.5
    # Annealed exploration (H-Net++): logistic noise on hard selection early in training
    gumbel_tau: float = 0.0
    gumbel_anneal_frac: float = 0.25
    # Optional annealed local-entropy warmup prior (Stage 0 only)
    entropy_prior: float = 0.0
    entropy_anneal_frac: float = 0.15
    # Optional staged Stage-1 warmup for 2-stage runs
    stage1_warmup_frac: float = 0.15
    # Boundary-invariant Engram multi-scale byte n-grams (input)
    engram_orders: tuple[int, ...] = ()
    engram_buckets: int = 12_288
    # Multiplicative FiLM conditioning in decoder blocks
    film_decoder: bool = True
    # Boundary-invariant Trie-factorized prefix-modulated trunk readout (output)
    trie_orders: tuple[int, ...] = ()
    trie_buckets: int = 6_144
    # Optional per-order bucket sizes for TriePrefixReadout (empty = uniform trie_buckets).
    # When set and order 1 is present, order 1 uses a direct unigram table (zero dead rows).
    trie_order_buckets: tuple[int, ...] = ()
    # Chunk-anchored hashed lexical memories (Stage 0):
    # - chunk_mem_bits > 0: Engram-gated completed-chunk word embedding into Lift
    # - chunk_mem_hashes > 1: multi-salt dual/k-hash average for collision resistance
    # - chunk_trie_bits > 0: chunk-prefix modulated trunk readout (row 0 = dedicated chunk-start slot)
    chunk_mem_bits: int = 0
    chunk_mem_hashes: int = 1
    chunk_trie_bits: int = 0
    # Factored low-rank lexical table widths (0 = full model/inner dim, zero projection).
    # Storing lexical rows at d/4 gives 4x more unique n-grams/words and 4x less gather BW.
    engram_dim: int = 0
    trie_dim: int = 0
    chunk_mem_dim: int = 0
    chunk_trie_dim: int = 0
    # Prev-chunk transition readout (fixes word-start blindness when ChunkPrefixReadout resets).
    prev_chunk_bits: int = 0
    prev_chunk_dim: int = 0
    # Decoupled Dechunk EMA overwrite gate (removes pool vs EMA router gradient conflict).
    decouple_ema_gate: bool = False
    # Decoupled continuous rotary pool forget gate (r_t) from the binary compute trigger (e_t).
    decouple_pool_gate: bool = False
    # Training-only Next-Chunk Multi-Byte MTP directly on main trunk z_k (0 inference FLOPs).
    mtp_bytes: int = 0
    mtp_weight: float = 0.25
    # Training-only Chunk-Level NextLat dynamics + 257-way anchored KL (0 inference FLOPs):
    # predicts z_{k+1}.detach() from (z_k, lifted[k+1].detach()) via NextLatDynamicsModel,
    # anchored by byte-0 CE of chunk k+2 so nextlat_head cannot collapse.
    nextlat_weight: float = 0.0
    nextlat_proj_factor: float = 0.25
    nextlat_kl_weight: float = 1.0
    nextlat_cos_weight: float = 0.5
    # Counterfactual Value-of-Information (VoI) routing:
    # - "nextlat": legacy 1-byte proxy via nextlat_head (voi_weight, voi_quantile, voi_tau_cap)
    # - "regress": Rank #1 calibrated VoIRegressor predicting exact H-byte full-pipeline
    #   counterfactual VoI (nats/chunk), shadow-trained during voi_warmup_frac then used as
    #   pure threshold trigger e_t = (V_phi(s_t) > voi_lambda) with comp=0 forever!
    voi_mode: str = "none"
    voi_weight: float = 0.0
    voi_quantile: float = 0.5
    voi_tau_cap: float = 0.25
    voi_lambda: float = 0.5
    voi_horizon: int = 64
    voi_spacing: int = 256
    voi_probe_rows: int = 1
    voi_probe_every: int = 2
    voi_warmup_frac: float = 0.15
    # v6 fixes for VoIRegressor (grounded in 44058 boundary-reversal & Nash-trap audit):
    # - voi_loss="mse": strictly proper scoring rule for E[VoI | s_t] (vs Huber pseudo-median)
    # - voi_real_dt=True: 2-pass causal fixed-point dt from actual trunk fires (not pool_gate!)
    # - voi_shift_prob: fraction of probe calls running paired 10<->01 boundary-shift probes
    voi_loss: str = "huber"
    voi_real_dt: bool = False
    voi_shift_prob: float = 0.0
    voi_clip: float = 10.0
    # Content-addressed Product-Key Memory (PKM) on main trunk z_k (replaces hash-only recall):
    pkm_n_sub: int = 0
    pkm_heads: int = 1
    pkm_key_dim: int = 64
    pkm_val_dim: int = 128
    pkm_top_k: int = 8
    # Optional byte-level Product-Key Memory directly before `self.head` (decoupled from chunking!):
    dec_pkm_n_sub: int = 0
    dec_pkm_heads: int = 1
    dec_pkm_key_dim: int = 64
    dec_pkm_val_dim: int = 128
    dec_pkm_top_k: int = 8
    # v8 PKM placement, stability, and direct-logit readout upgrades:
    # - pkm_placement: "post" (after main.final_norm), "mid" (after main.blocks[mid-1] so k3T1
    #   attends over retrieved facts!), or "both" (mid_pkm + post pkm).
    # - pkm_values_fp32: store PKM value tables in fp32 to prevent bf16 ULP rounding stall.
    # - pkm_opt_mode: "v8" gives PKM values AdamW lr=0.20, wd=0.0 and PKM keys per-head Muon wd=0.0.
    # - dec_pkm_logit_out: dec_pkm projects directly to BYTE_VOCAB logits pre-softcap (no rank-256 bottleneck).
    pkm_placement: str = "post"
    pkm_values_fp32: bool = False
    pkm_opt_mode: str = "legacy"
    dec_pkm_logit_out: bool = False
    # Training-only Chunk-Level InfoNCE loss (0 inference FLOPs): atomic whole-chunk identity
    # gradient between z_k and stopgrad(lifted[k+1]) with same-hash false-negative masking.
    chunk_infonce_weight: float = 0.0
    chunk_infonce_dim: int = 128
    chunk_infonce_temp: float = 0.1
    # Attention backend for packed variable-length sequences ("flex" or SM120 FA4 "fa4").
    attn_backend: str = "flex"
    # Optimizer LR mode
    lr_mode: str = "uniform"

    def __post_init__(self):
        if self.confidence not in CONFIDENCES:
            raise ValueError(f"confidence must be one of {CONFIDENCES}, got {self.confidence!r}")
        if self.lr_mode not in LR_MODES:
            raise ValueError(f"lr_mode must be one of {LR_MODES}, got {self.lr_mode!r}")
        if self.ratio_mode not in RATIO_MODES:
            raise ValueError(f"ratio_mode must be one of {RATIO_MODES}, got {self.ratio_mode!r}")
        if self.rate_lambda < 0:
            raise ValueError(f"rate_lambda must be non-negative, got {self.rate_lambda}")
        if not 0.0 <= self.rd_warmup_frac <= 1.0 or self.rd_ramp_frac < 0.0:
            raise ValueError("rd_warmup_frac must be in [0, 1] and rd_ramp_frac must be >= 0")
        if self.attn_backend not in ATTN_BACKENDS:
            raise ValueError(f"attn_backend must be one of {ATTN_BACKENDS}, got {self.attn_backend!r}")
        if self.mtp_bytes < 0 or self.mtp_weight < 0:
            raise ValueError("mtp_bytes and mtp_weight must be non-negative")
        if self.engram_dim < 0 or self.trie_dim < 0 or self.chunk_mem_dim < 0 or self.chunk_trie_dim < 0:
            raise ValueError("factored lexical dims must be non-negative")
        if self.prev_chunk_bits < 0 or self.prev_chunk_dim < 0:
            raise ValueError("prev_chunk_bits and prev_chunk_dim must be non-negative")
        if self.prev_chunk_bits > 0 and self.chunk_trie_bits == 0:
            raise ValueError("prev_chunk_bits > 0 requires chunk_trie_bits > 0")
        if self.mtp_bytes > 0 and len(self.stages) > 1:
            raise ValueError("mtp_bytes > 0 is currently supported only for 1-stage models")
        if self.nextlat_weight < 0 or self.nextlat_kl_weight < 0 or self.nextlat_cos_weight < 0:
            raise ValueError("nextlat weights must be non-negative")
        if self.nextlat_weight > 0 and len(self.stages) > 1:
            raise ValueError("nextlat_weight > 0 is currently supported only for 1-stage models")
        if self.voi_mode not in VOI_MODES:
            raise ValueError(f"voi_mode must be one of {VOI_MODES}, got {self.voi_mode!r}")
        if self.voi_weight < 0 or not 0.0 < self.voi_quantile < 1.0 or self.voi_tau_cap < 0.0:
            raise ValueError(f"invalid VoI config: voi_weight={self.voi_weight}, voi_quantile={self.voi_quantile}, voi_tau_cap={self.voi_tau_cap}")
        if self.voi_weight > 0 and self.voi_mode in ("none", "nextlat") and self.nextlat_weight <= 0:
            raise ValueError("voi_weight > 0 requires nextlat_weight > 0 (reuses anchored nextlat_head)")
        if self.voi_mode == "regress" and len(self.stages) > 1:
            raise ValueError("voi_mode='regress' is currently supported only for 1-stage models")
        if self.voi_horizon < 1 or self.voi_spacing < 2 or self.voi_probe_rows < 1 or self.voi_probe_every < 1:
            raise ValueError("voi_horizon/spacing/probe_rows/probe_every must be positive")
        if not 0.0 <= self.voi_warmup_frac <= 1.0:
            raise ValueError("voi_warmup_frac must be in [0, 1]")
        if self.voi_loss not in ("huber", "mse"):
            raise ValueError(f"voi_loss must be 'huber' or 'mse', got {self.voi_loss!r}")
        if not 0.0 <= self.voi_shift_prob <= 1.0 or self.voi_clip <= 0.0:
            raise ValueError(f"invalid voi_shift_prob={self.voi_shift_prob} or voi_clip={self.voi_clip}")
        if self.pkm_n_sub < 0 or self.pkm_heads < 1 or self.dec_pkm_n_sub < 0 or self.dec_pkm_heads < 1:
            raise ValueError(f"invalid PKM config: pkm_n_sub={self.pkm_n_sub}, pkm_heads={self.pkm_heads}, dec_pkm_n_sub={self.dec_pkm_n_sub}, dec_pkm_heads={self.dec_pkm_heads}")
        if self.pkm_placement not in PKM_PLACEMENTS:
            raise ValueError(f"pkm_placement must be one of {PKM_PLACEMENTS}, got {self.pkm_placement!r}")
        if self.pkm_opt_mode not in PKM_OPT_MODES:
            raise ValueError(f"pkm_opt_mode must be one of {PKM_OPT_MODES}, got {self.pkm_opt_mode!r}")
        if self.chunk_infonce_weight < 0.0 or self.chunk_infonce_dim < 2 or self.chunk_infonce_temp <= 0.0:
            raise ValueError(
                f"invalid chunk_infonce config: weight={self.chunk_infonce_weight}, dim={self.chunk_infonce_dim}, temp={self.chunk_infonce_temp}"
            )
        if self.chunk_infonce_weight > 0.0 and len(self.stages) > 1:
            raise ValueError("chunk_infonce_weight > 0 is currently supported only for 1-stage models")
        if not self.stages:
            raise ValueError("hnet3 needs at least one chunking stage")
        if self.logit_cap <= 0:
            raise ValueError("logit_cap must be positive")
        if not 0 < self.max_chunk_fraction <= 1:
            raise ValueError("max_chunk_fraction must be in (0, 1]")
        if self.trie_order_buckets and len(self.trie_order_buckets) != len(self.trie_orders):
            raise ValueError(
                f"trie_order_buckets length ({len(self.trie_order_buckets)}) must match trie_orders ({len(self.trie_orders)})"
            )
        if self.trie_order_buckets and any(b <= 0 for b in self.trie_order_buckets):
            raise ValueError(f"trie_order_buckets must be positive: {self.trie_order_buckets}")
        if self.trie_order_buckets:
            for n, b in zip(self.trie_orders, self.trie_order_buckets):
                if n == 1 and b < BYTE_VOCAB:
                    raise ValueError(f"trie_order_buckets entry for order 1 must be >= {BYTE_VOCAB}, got {b}")
        if not 1 <= self.chunk_mem_hashes <= len(_CHUNK_HASH_SALTS):
            raise ValueError(
                f"chunk_mem_hashes must be in [1, {len(_CHUNK_HASH_SALTS)}], got {self.chunk_mem_hashes}"
            )
        dims = [s.dim for s in self.stages] + [self.main.dim]
        if dims != sorted(dims):
            raise ValueError(f"stage widths must not shrink inward: {dims}")
        for s in self.stages:
            if s.target <= 1.0:
                raise ValueError("stage target must exceed 1.0")
            if s.dim % 2 != 0:
                raise ValueError("stage dim must be even for rotary soft-chunk pooling")
            parse_layout(s.encoder), parse_layout(s.decoder)
        parse_layout(self.main.layout)

    @property
    def nominal_bytes_per_chunk(self) -> float:
        return math.prod(s.target for s in self.stages)


def packed_capacity_grid(limit: int, tile: int = 256) -> tuple[int, ...]:
    """Static packed-sequence capacities up to ``limit`` (multiples of ``tile``).
    Near steady-state batch totals, CLT keeps packed counts within ~2%, so only
    2--4 capacities compile during a full run."""
    limit = max(tile, tile * math.ceil(limit / tile))
    grid = [tile]
    while grid[-1] < limit:
        nxt = tile * math.ceil(grid[-1] * (2.0**0.125) / tile)
        if nxt == grid[-1]:
            nxt += tile
        grid.append(min(limit, nxt))
    return tuple(grid)


def chunk_slots(length: int, fraction: float) -> int:
    return max(64, min(length, 64 * math.ceil(length * fraction / 64)))


def stage_lr_scales(config: HNet3Config, mode: str) -> tuple[float, ...]:
    S = len(config.stages)
    if mode == "uniform":
        return (1.0,) * (S + 1)
    targets = [s.target for s in config.stages] + [1.0]
    total = math.prod(targets)
    raw = [math.sqrt(4.6 * math.prod(targets[s:]) / total) for s in range(S + 1)]
    return tuple(r / raw[-1] for r in raw)


# --------------------------------------------------------------------------
# Packed cu_seqlens-aware blocks (subclass engine blocks for exact init & optim)
# --------------------------------------------------------------------------


class PackedKimiDeltaAttention(KimiDeltaAttention):
    """KimiDeltaAttention supporting packed ``cu_seqlens`` on ``(1, M, D)``."""

    @torch.compiler.disable
    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
    ) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        q, _ = self.q_conv1d(x=self.q_proj(x), output_final_state=False, cu_seqlens=cu_seqlens)
        k, _ = self.k_conv1d(x=self.k_proj(x), output_final_state=False, cu_seqlens=cu_seqlens)
        v, _ = self.v_conv1d(x=self.v_proj(x), output_final_state=False, cu_seqlens=cu_seqlens)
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
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        gate = self.g_b_proj(self.g_a_proj(x)).view(shape)
        return self.o_proj(self.o_norm(y, gate).reshape(B, T, self.projection_size))


@torch.compiler.disable
def _fa4_varlen_attn(
    q_bthd: Tensor,
    k_bthd: Tensor,
    v_bthd: Tensor,
    cu_seqlens_i32: Tensor,
    cu_seqlens_cpu: Tensor,
    scale: float = 0.12,
    window: int | None = None,
) -> Tensor:
    from flash_attn.cute.interface import flash_attn_varlen_func

    assert q_bthd.size(0) == 1, f"FA4 varlen expects B==1 packed sequence, got B={q_bthd.size(0)}"
    max_seqlen = int((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item())
    window_size = (window - 1, 0) if window is not None else (None, None)
    y = flash_attn_varlen_func(
        q_bthd.squeeze(0),
        k_bthd.squeeze(0),
        v_bthd.squeeze(0),
        cu_seqlens_q=cu_seqlens_i32,
        cu_seqlens_k=cu_seqlens_i32,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
    )
    if isinstance(y, tuple):
        y = y[0]
    return y.unsqueeze(0)


class PackedCausalSelfAttention(CausalSelfAttention):
    """Global causal attention supporting document-masked packed FlexAttention or FA4 varlen."""

    def __init__(self, dim: int, head_dim: int, nope: bool, use_fa4: bool = False):
        super().__init__(dim, head_dim, nope)
        self.use_fa4 = use_fa4

    def forward(
        self,
        x: Tensor,
        block_mask: BlockMask | Tensor | None = None,
        cu_seqlens_i32: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
    ) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(shape)
        q = norm(self.q(x).view(shape)).type_as(v)
        k = norm(self.k(x).view(shape)).type_as(v)
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        if (
            self.use_fa4
            and x.is_cuda
            and B == 1
            and q.dtype in (torch.float16, torch.bfloat16)
            and cu_seqlens_i32 is not None
            and cu_seqlens_cpu is not None
        ):
            y = _fa4_varlen_attn(q, k, v, cu_seqlens_i32, cu_seqlens_cpu, scale=0.12, window=None)
            return self.proj(y.reshape(B, T, -1))
        if block_mask is not None and isinstance(block_mask, BlockMask):
            y = flex_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                block_mask=block_mask,
                scale=0.12,
                kernel_options=LOCAL_FLEX_OPTIONS,
            )
        elif block_mask is not None:
            # Boolean (T, T) mask fallback for CPU contract tests
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=block_mask,
                scale=0.12,
            )
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                scale=0.12,
                is_causal=True,
            )
        return self.proj(y.transpose(1, 2).reshape(B, T, -1))


def _apply_rotary_with_pos(rotary: Rotary, x_bthd: Tensor, pos_ids: Tensor | None) -> Tensor:
    if pos_ids is None:
        return rotary(x_bthd)
    theta = pos_ids.float()[..., None] * rotary.angular_freq[None, None, :]
    cos, sin = theta.cos()[:, :, None, :], theta.sin()[:, :, None, :]
    x1, x2 = x_bthd.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), 3).type_as(x_bthd)


class PackedLocalAttention(LocalAttention):
    """Sliding-window causal attention with optional packed document mask & local positions."""

    def forward(
        self,
        x: Tensor,
        block_mask: BlockMask | Tensor,
        pos_ids: Tensor | None = None,
    ) -> Tensor:
        B, T, _ = x.shape
        shape = (B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(shape)
        q = _apply_rotary_with_pos(self.rotary, norm(self.q(x).view(shape)), pos_ids).type_as(v)
        k = _apply_rotary_with_pos(self.rotary, norm(self.k(x).view(shape)), pos_ids).type_as(v)
        if isinstance(block_mask, BlockMask):
            y = flex_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                block_mask=block_mask,
                scale=0.12,
                kernel_options=LOCAL_FLEX_OPTIONS,
            )
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=block_mask,
                scale=0.12,
            )
        return self.proj(y.transpose(1, 2).reshape(B, T, -1))


def _pack_bool_blocks(mask_2d: Tensor) -> tuple[Tensor, Tensor]:
    """Convert ``(NB, NB)`` bool block-activity matrix into ``BlockMask.from_kv_blocks`` tensors."""
    NB = mask_2d.size(0)
    counts = mask_2d.sum(dim=-1, dtype=torch.int32)
    order = torch.argsort(mask_2d.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
    return counts.view(1, 1, NB), order.view(1, 1, NB, NB)


def build_doc_block_mask(doc_id: Tensor, window: int | None = None) -> BlockMask | Tensor:
    """Analytical O((M/128)^2) causal document-isolated BlockMask for packed length ``M``.

    Exploits the monotonicity of ``doc_id`` to classify 128x128 tiles directly
    without materializing an M x M boolean matrix (uses ~40 KB instead of 4 GiB
    at M = 25,600).
    """
    M = doc_id.size(0)
    if not doc_id.is_cuda:
        idx = torch.arange(M, device=doc_id.device)
        causal = idx[:, None] >= idx[None, :]
        same_doc = doc_id[:, None] == doc_id[None, :]
        if window is not None:
            causal = causal & ((idx[:, None] - idx[None, :]) < window)
        return causal & same_doc

    BLOCK_SIZE = 128
    NB = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    pad = NB * BLOCK_SIZE - M
    if pad > 0:
        doc_pad = torch.cat([doc_id, (doc_id[-1:] + 1).expand(pad)])
    else:
        doc_pad = doc_id
    d_blocks = doc_pad.view(NB, BLOCK_SIZE)
    doc_first = d_blocks[:, 0]
    doc_last = d_blocks[:, -1]
    same_single = doc_first == doc_last

    q_blk = torch.arange(NB, device=doc_id.device)[:, None]
    kv_blk = torch.arange(NB, device=doc_id.device)[None, :]
    any_valid = (q_blk >= kv_blk) & (doc_last[None, :] >= doc_first[:, None])
    if window is not None:
        any_valid = any_valid & (((q_blk - kv_blk - 1) * BLOCK_SIZE + 1) < window)

    full_limit = M // BLOCK_SIZE
    full = (
        (q_blk > kv_blk)
        & (q_blk < full_limit)
        & (kv_blk < full_limit)
        & same_single[:, None]
        & same_single[None, :]
        & (doc_first[:, None] == doc_first[None, :])
    )
    if window is not None:
        full = full & (((q_blk - kv_blk + 1) * BLOCK_SIZE - 1) < window)
    partial = any_valid & (~full)

    if window is None:
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_id[q_idx] == doc_id[kv_idx])
    else:
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (q_idx - kv_idx < window) & (doc_id[q_idx] == doc_id[kv_idx])

    kv_num, kv_idx = _pack_bool_blocks(partial)
    full_num, full_idx = _pack_bool_blocks(full)
    return BlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=mask_mod,
        seq_lengths=(M, M),
    )


def build_window_mask(seq_len: int, window: int, device) -> BlockMask | Tensor:
    if torch.device(device).type != "cuda":
        idx = torch.arange(seq_len, device=device)
        return (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < window)
    return sliding_window_mask(seq_len, window, device)


class Block(nn.Module):
    def __init__(self, config: StackConfig, mixer: str, mlp: bool, use_fa4: bool = False):
        super().__init__()
        self.mixer_type = mixer
        self.windowed = mixer == "a"
        self.norm1 = RMSNorm(config.dim)
        if mixer == "k":
            self.attn = PackedKimiDeltaAttention(config.dim, config.head_dim, config.kda_heads)
        elif mixer == "a":
            self.attn = PackedLocalAttention(config.dim, config.head_dim)
        else:
            self.attn = PackedCausalSelfAttention(config.dim, config.head_dim, config.nope, use_fa4=use_fa4)
        self.mlp = ReluSquaredMLP(config.dim, config.mlp_hidden or 4 * config.dim) if mlp else None
        self.norm2 = RMSNorm(config.dim) if mlp else None

    def forward(
        self,
        x: Tensor,
        local_mask: BlockMask | Tensor | None = None,
        global_mask: BlockMask | Tensor | None = None,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
        pos_ids: Tensor | None = None,
        cu_seqlens_i32: Tensor | None = None,
    ) -> Tensor:
        h = self.norm1(x)
        if self.mixer_type == "k":
            x = x + self.attn(h, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
        elif self.mixer_type == "a":
            x = x + self.attn(h, local_mask, pos_ids=pos_ids)
        else:
            x = x + self.attn(h, global_mask, cu_seqlens_i32=cu_seqlens_i32, cu_seqlens_cpu=cu_seqlens_cpu)
        if self.mlp is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class Stack(nn.Module):
    def __init__(self, config: StackConfig, layout: str, use_fa4: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(config, m, mlp, use_fa4=use_fa4) for m, mlp in parse_layout(layout))
        self.final_norm = RMSNorm(config.dim)
        self.windowed = any(b.windowed for b in self.blocks)
        self.has_global = any(b.mixer_type == "t" for b in self.blocks)
        self.use_fa4 = use_fa4
        self.window = config.window

    def forward(
        self,
        x: Tensor,
        local_mask: BlockMask | Tensor | None = None,
        global_mask: BlockMask | Tensor | None = None,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
        pos_ids: Tensor | None = None,
        cu_seqlens_i32: Tensor | None = None,
    ) -> Tensor:
        for block in self.blocks:
            x = block(x, local_mask, global_mask, cu_seqlens, cu_seqlens_cpu, pos_ids, cu_seqlens_i32)
        return self.final_norm(x)

    def forward_range(
        self,
        x: Tensor,
        local_mask: BlockMask | Tensor | None = None,
        global_mask: BlockMask | Tensor | None = None,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
        pos_ids: Tensor | None = None,
        cu_seqlens_i32: Tensor | None = None,
        *,
        start: int,
        end: int,
        apply_final_norm: bool = False,
    ) -> Tensor:
        for block in self.blocks[start:end]:
            x = block(x, local_mask, global_mask, cu_seqlens, cu_seqlens_cpu, pos_ids, cu_seqlens_i32)
        return self.final_norm(x) if apply_final_norm else x


class FiLMDecoder(Stack):
    """Decoder stack with multiplicative FiLM trunk conditioning before every block."""

    def __init__(self, config: StackConfig, layout: str, inner_dim: int, film: bool = True):
        super().__init__(config, layout)
        self.film = film
        self.beta = nn.ModuleList(Linear(inner_dim, config.dim, bias=False) for _ in self.blocks)
        self.gamma = nn.ModuleList(Linear(inner_dim, config.dim, bias=False) for _ in self.blocks) if film else None

    def forward(
        self,
        x: Tensor,
        inner: Tensor,
        local_mask: BlockMask | Tensor | None = None,
        global_mask: BlockMask | Tensor | None = None,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
        pos_ids: Tensor | None = None,
    ) -> Tensor:
        for i, block in enumerate(self.blocks):
            shift = self.beta[i](inner)
            if self.gamma is not None:
                scale = self.gamma[i](inner)
                x_in = x * (1.0 + scale) + shift
            else:
                x_in = x + shift
            x = block(x_in, local_mask, global_mask, cu_seqlens, cu_seqlens_cpu, pos_ids)
        return self.final_norm(x)


# --------------------------------------------------------------------------
# Boundary-invariant sparse lexical substrate (Engram input + Trie readout)
# --------------------------------------------------------------------------


# Independent odd 64-bit salts for multi-hash ChunkWordMemory.
_CHUNK_HASH_SALTS = (
    0x0000000000000000,
    -0x61C8864680B583EB,  # signed int64 wrap of 0x9E3779B97F4A7C15
    -0x40A7B892E31B1A47,  # signed int64 wrap of 0xBF58476D1CE4E5B9
    -0x6B2FB644ECCEEB4D,  # signed int64 wrap of 0x94D049BB133114B3
)


def raw_ngram_hashes(x: Tensor, max_order: int) -> Tensor:
    """Compute mixed 64-bit causal n-gram hashes ``(max_order, B, T)`` ONCE.
    Order ``n`` sits at index ``n - 1``. Matches ``pretraining.engine.layers.hashed_ngram_ids``
    bit-for-bit after ``torch.remainder(hashes[n - 1], buckets)``."""
    x_l = x.long()
    pad = torch.full_like(x_l[:, :1], BYTE_VOCAB)
    h = torch.zeros_like(x_l)
    shifted = x_l
    out = []
    for i in range(max_order):
        if i:
            shifted = torch.cat([pad.expand(-1, i), x_l[:, :-i]], dim=1)
        h = (h * 0x100000001B3) ^ (shifted + 1)
        mixed = h ^ (h >> 29)
        mixed = mixed * 0x5BD1E995
        out.append(mixed ^ (mixed >> 32))
    return torch.stack(out)


def _lookup_bag_sum(ids_flat: Tensor, weight: Tensor) -> Tensor:
    """Exact fp32 multi-order embedding lookup + sum (replaces ``F.embedding_bag``
    which was both 0.30 ms/mb slower under ``torch.compile`` on RTX 5090 and the
    prime suspect for the intermittent post-``f969da7`` eval-only NaNs)."""
    cols = ids_flat.unbind(-1)
    out = F.embedding(cols[0], weight).float()
    for c in cols[1:]:
        out = out + F.embedding(c, weight).float()
    return out.type_as(weight)


class EngramByteEmbed(nn.Module):
    """Raw byte embedding plus Engram-gated multi-scale hashed byte n-grams.

    Boundary-invariant: gives the encoder and router immediate lexical and
    morphological identity regardless of where dynamic boundaries fall.
    """

    def __init__(self, dim: int, orders: tuple[int, ...], buckets: int, table_dim: int = 0):
        super().__init__()
        self.dim = dim
        self.orders = orders
        self.buckets = buckets
        self.table_dim = table_dim if (0 < table_dim < dim) else dim
        self.byte_embed = nn.Embedding(EMBED_VOCAB, dim).bfloat16()
        self.ngram_embed = (
            nn.Embedding(len(orders) * buckets, self.table_dim).bfloat16() if orders else None
        )
        self.ngram_proj = (
            Linear(self.table_dim, dim, bias=False) if (orders and self.table_dim != dim) else None
        )
        self.ngram_gain = nn.Parameter(torch.zeros(dim)) if orders else None
        self.in_norm = RMSNorm(dim)

    def forward(self, inputs: Tensor, raw_hashes: Tensor | None = None) -> Tensor:
        B, T = inputs.shape
        e_byte = self.byte_embed(inputs)
        if self.ngram_embed is None:
            return self.in_norm(e_byte.float()).type_as(self.byte_embed.weight)
        with torch.no_grad():
            if raw_hashes is not None:
                ids = torch.stack(
                    [torch.remainder(raw_hashes[n - 1], self.buckets) + idx * self.buckets for idx, n in enumerate(self.orders)],
                    dim=-1,
                )
            else:
                ids = hashed_ngram_ids(inputs, self.orders, self.buckets).permute(1, 2, 0)
            ids_flat = ids.reshape(B * T, len(self.orders))
        scale = 1.0 / math.sqrt(len(self.orders))
        e_ng = _lookup_bag_sum(ids_flat, self.ngram_embed.weight).view(B, T, self.table_dim)
        if self.ngram_proj is not None:
            e_ng = self.ngram_proj(norm(e_ng.float()).type_as(e_ng))
        e_byte_f = e_byte.float()
        e_ng_f = e_ng.float() * scale
        # Engram context gate: damps hash collisions that disagree with the byte state
        agreement = (norm(e_byte_f) * norm(e_ng_f)).sum(-1, keepdim=True) / math.sqrt(self.dim)
        gated = e_ng_f * torch.sigmoid(agreement)
        return self.in_norm(e_byte_f + self.ngram_gain * gated).type_as(self.byte_embed.weight)


class ChunkWordMemory(nn.Module):
    """Engram-gated lookup embedding for each completed chunk's exact byte string,
    added into the lifted chunk vector before the main trunk. Row 0 is padding.

    When ``num_hashes > 1``, uses independent salted tables averaged via
    ``1/sqrt(num_hashes)`` to slash hash collisions without extra FLOPs.
    When ``0 < table_dim < inner_dim``, uses a factored low-rank table + linear
    projection so the same parameter budget holds 4x-8x more unique words.
    """

    def __init__(self, bits: int, inner_dim: int, num_hashes: int = 1, table_dim: int = 0):
        super().__init__()
        if not 1 <= num_hashes <= len(_CHUNK_HASH_SALTS):
            raise ValueError(f"num_hashes must be in [1, {len(_CHUNK_HASH_SALTS)}], got {num_hashes}")
        self.bits = bits
        self.inner_dim = inner_dim
        self.num_hashes = num_hashes
        self.table_dim = table_dim if (0 < table_dim < inner_dim) else inner_dim
        table_rows = (1 << bits) + 1 if num_hashes == 1 else num_hashes * (1 << bits) + 1
        self.embed = nn.Embedding(table_rows, self.table_dim).bfloat16()
        self.proj = Linear(self.table_dim, inner_dim, bias=False) if self.table_dim != inner_dim else None
        self.gain = nn.Parameter(torch.zeros(inner_dim))

    def ids_from_strings(self, strings: Tensor, valid_slot: Tensor) -> Tensor:
        """Return ``(1, M)`` ids when ``num_hashes == 1`` or ``(M, K)`` ids when ``num_hashes > 1``."""
        if self.num_hashes == 1:
            return torch.where(
                valid_slot,
                hash_bucket(strings, self.bits),
                strings.new_zeros(valid_slot.shape),
            ).unsqueeze(0)
        stride = 1 << self.bits
        cols = []
        zeros = strings.new_zeros(valid_slot.shape)
        for h_idx in range(self.num_hashes):
            salt = _CHUNK_HASH_SALTS[h_idx]
            mixed = strings if h_idx == 0 else (strings ^ salt) * 0x5BD1E995
            mixed = mixed if h_idx == 0 else (mixed ^ (mixed >> 32))
            bucket = torch.remainder(mixed, stride) + 1 + h_idx * stride
            cols.append(torch.where(valid_slot, bucket, zeros))
        return torch.stack(cols, dim=-1)

    def forward(self, lifted: Tensor, chunk_ids: Tensor) -> Tensor:
        if self.num_hashes == 1:
            mem = self.embed(chunk_ids)
        else:
            B, M, _ = lifted.shape
            mem = _lookup_bag_sum(chunk_ids.reshape(B * M, self.num_hashes), self.embed.weight).view(B, M, self.table_dim)
            mem = mem * (1.0 / math.sqrt(self.num_hashes))
        if self.proj is not None:
            mem = self.proj(norm(mem.float()).type_as(mem))
        mem = mem.float()
        agreement = (norm(lifted.float()) * norm(mem)).sum(-1, keepdim=True) / math.sqrt(self.inner_dim)
        return lifted + (self.gain * (mem * torch.sigmoid(agreement))).type_as(lifted)


class ChunkPrefixReadout(nn.Module):
    """Chunk-anchored prefix-modulated trunk readout into the 257-way byte head.

    Row 0 is the empty prefix right after a chunk closes (dedicated shared
    next-chunk-start readout); rows ``1..2**bits`` hash the current chunk's
    prefix bytes so far. When ``prev_bits > 0``, also adds a disjoint
    prev-chunk transition embedding firing right at chunk starts to eliminate
    word-start blindness.
    """

    def __init__(
        self,
        bits: int,
        inner_dim: int,
        table_dim: int = 0,
        prev_bits: int = 0,
        prev_dim: int = 0,
    ):
        super().__init__()
        self.bits = bits
        self.inner_dim = inner_dim
        self.table_dim = table_dim if (0 < table_dim < inner_dim) else inner_dim
        self.prefix_out = nn.Embedding((1 << bits) + 1, self.table_dim).bfloat16()
        self.prefix_proj = Linear(self.table_dim, inner_dim, bias=False) if self.table_dim != inner_dim else None
        self.prev_bits = prev_bits
        self.prev_dim = (prev_dim if (0 < prev_dim < inner_dim) else inner_dim) if prev_bits > 0 else 0
        self.prev_out = nn.Embedding((1 << prev_bits) + 1, self.prev_dim).bfloat16() if prev_bits > 0 else None
        self.prev_proj = (
            Linear(self.prev_dim, inner_dim, bias=False)
            if (prev_bits > 0 and self.prev_dim != inner_dim)
            else None
        )
        self.prefix_gain = nn.Parameter(torch.full((inner_dim,), 0.1))
        self.head = Linear(inner_dim, BYTE_VOCAB, bias=False)

    def forward(self, inner: Tensor, prefix_ids: Tensor, prev_ids: Tensor | None = None) -> Tensor:
        m = self.prefix_out(prefix_ids)
        if self.prefix_proj is not None:
            m = self.prefix_proj(norm(m.float()).type_as(m))
        m_f = m.float()
        if self.prev_out is not None and prev_ids is not None:
            pm = self.prev_out(prev_ids)
            if self.prev_proj is not None:
                pm = self.prev_proj(norm(pm.float()).type_as(pm))
            pm_f = torch.where((prev_ids > 0).unsqueeze(-1), pm.float(), 0.0)
            m_f = m_f + pm_f
        inner_f = inner.float()
        agreement = (norm(inner_f) * norm(m_f)).sum(-1, keepdim=True) / math.sqrt(self.inner_dim)
        mod = 1.0 + self.prefix_gain * (m_f * torch.sigmoid(agreement))
        return self.head((inner_f * mod).type_as(inner))


class TriePrefixReadout(nn.Module):
    """Boundary-invariant prefix-modulated trunk readout into the 257-way byte head.

    Hashes the trailing ``m in trie_orders`` bytes to produce a modulation vector
    ``m_t in R^{d_main}`` and scores ``W_trie(z_routed * (1 + gain * m_t))``.
    Acts as a differentiable trie-factorized LM head at <1M FLOPs/byte.

    When ``order_buckets`` is provided, uses per-order table sizes and maps
    order 1 directly to ``inputs`` (zero hashing and zero dead rows).
    When ``0 < table_dim < inner_dim``, uses a factored low-rank table + linear
    projection so the same parameter budget holds 4x-8x more unique n-grams.
    """

    def __init__(
        self,
        inner_dim: int,
        orders: tuple[int, ...],
        buckets: int,
        order_buckets: tuple[int, ...] = (),
        table_dim: int = 0,
    ):
        super().__init__()
        self.inner_dim = inner_dim
        self.orders = orders
        self.buckets = buckets
        self.order_buckets = order_buckets
        self.table_dim = table_dim if (0 < table_dim < inner_dim) else inner_dim
        if order_buckets:
            offsets = []
            cur = 0
            for b in order_buckets:
                offsets.append(cur)
                cur += b
            self.order_offsets = tuple(offsets)
            total_rows = cur
        else:
            self.order_offsets = tuple(i * buckets for i in range(len(orders)))
            total_rows = len(orders) * buckets
        self.prefix_embed = nn.Embedding(total_rows, self.table_dim).bfloat16()
        self.prefix_proj = (
            Linear(self.table_dim, inner_dim, bias=False) if self.table_dim != inner_dim else None
        )
        self.prefix_gain = nn.Parameter(torch.full((inner_dim,), 0.1))
        self.head = Linear(inner_dim, BYTE_VOCAB, bias=False)

    def forward(self, inner: Tensor, inputs: Tensor, raw_hashes: Tensor | None = None) -> Tensor:
        B, T, _ = inner.shape
        with torch.no_grad():
            if self.order_buckets:
                cols = []
                for n, b, off in zip(self.orders, self.order_buckets, self.order_offsets):
                    if n == 1:
                        cols.append(inputs.long().clamp(0, b - 1) + off)
                    elif raw_hashes is not None:
                        cols.append(torch.remainder(raw_hashes[n - 1], b) + off)
                    else:
                        cols.append(hashed_ngram_ids(inputs, (n,), b)[0] + off)
                ids_flat = torch.stack(cols, dim=-1).reshape(B * T, len(self.orders))
            elif raw_hashes is not None:
                ids_flat = torch.stack(
                    [torch.remainder(raw_hashes[n - 1], self.buckets) + off for n, off in zip(self.orders, self.order_offsets)],
                    dim=-1,
                ).reshape(B * T, len(self.orders))
            else:
                ids_flat = hashed_ngram_ids(inputs, self.orders, self.buckets).permute(1, 2, 0).reshape(B * T, len(self.orders))
        m = _lookup_bag_sum(ids_flat, self.prefix_embed.weight).view(B, T, self.table_dim)
        if self.prefix_proj is not None:
            m = self.prefix_proj(norm(m.float()).type_as(m))
        m = m.float() * (1.0 / math.sqrt(len(self.orders)))
        inner_f = inner.float()
        agreement = (norm(inner_f) * norm(m)).sum(-1, keepdim=True) / math.sqrt(self.inner_dim)
        mod = 1.0 + self.prefix_gain * (m * torch.sigmoid(agreement))
        return self.head((inner_f * mod).type_as(inner))


# --------------------------------------------------------------------------
# Router, Rotary Soft-Chunk Pooling, and Segment-Reset Dechunk EMA
# --------------------------------------------------------------------------


def _calibration_states(dim: int, device) -> Tensor:
    h = torch.randn(CALIBRATION_STATES, dim, device=device)
    return h / h.square().mean(-1, keepdim=True).sqrt()


class UnaryDeltaRouter(nn.Module):
    """Non-lazy end-of-chunk classifier reading ``[h_t, h_t - h_{t-1}]`` with
    logit softcap to prevent permanent sigmoid saturation."""

    def __init__(self, dim: int, target: float, logit_cap: float = 6.0):
        super().__init__()
        self.dim = dim
        self.target = target
        self.logit_cap = logit_cap
        self.hidden = Linear(2 * dim, dim // 2)
        self.out = Linear(dim // 2, 1)

    def logits(self, h: Tensor, doc_starts: Tensor) -> Tensor:
        B, L, D = h.shape
        h_prev = torch.cat([h.new_zeros(B, 1, D), h[:, :-1]], dim=1)
        h_prev = torch.where(doc_starts.unsqueeze(-1), h.new_zeros(()), h_prev)
        feat = torch.cat([h, h - h_prev], dim=-1)
        raw = self.out(self.hidden(feat).relu().square()).float().squeeze(-1)
        return self.logit_cap * torch.tanh(raw / self.logit_cap)

    def forward(self, h: Tensor, doc_starts: Tensor) -> Tensor:
        return self.logits(h, doc_starts)

    @torch.no_grad()
    def reset(self) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        normal_init(self.out.weight)
        self.out.bias.zero_()
        h = _calibration_states(self.dim, self.out.weight.device)
        h_prev = _calibration_states(self.dim, self.out.weight.device)
        feat = torch.cat([h, h - h_prev], dim=-1)
        raw = self.out(self.hidden(feat).relu().square()).squeeze(-1)
        scale = ROUTER_LOGIT_STD / raw.std().clamp(min=1e-6)
        self.out.weight.mul_(scale)
        q = (scale * raw).quantile(1.0 - 1.0 / self.target).item()
        self.out.bias.fill_(-q)


class EntropyPriorHead(nn.Module):
    """Detached local next-byte predictor providing an annealed warmup entropy
    prior for Stage 0 boundaries."""

    def __init__(self, dim: int):
        super().__init__()
        self.hidden = Linear(dim, dim)
        self.out = Linear(dim, BYTE_VOCAB)
        self.register_buffer("ent_mean", torch.tensor(2.5))
        self.register_buffer("ent_var", torch.tensor(1.0))

    def predict(self, h: Tensor) -> Tensor:
        return self.out(self.hidden(h.detach()).relu()).float()

    def prior_zscore(self, h: Tensor) -> Tensor:
        with torch.no_grad():
            logp = self.predict(h).log_softmax(-1)
            ent = -(logp.exp() * logp).sum(-1)
            if self.training:
                m = ent.mean()
                v = (ent - m).square().mean().clamp(min=0.05)
                self.ent_mean.lerp_(m, 0.05)
                self.ent_var.lerp_(v, 0.05)
            return ((ent - self.ent_mean) / self.ent_var.sqrt().clamp(min=0.2)).clamp(-3.0, 3.0)

    def loss(self, h: Tensor, inputs: Tensor, valid: Tensor) -> Tensor:
        logits = self.predict(h[:, :-1])
        nll = F.cross_entropy(logits.flatten(0, 1), inputs[:, 1:].flatten(), reduction="none")
        scored = valid[:, :-1]
        return torch.where(scored.flatten(), nll, 0.0).sum() / scored.sum().clamp(min=1)


class RotarySoftChunkPool(nn.Module):
    """Causal HiT soft-chunk rotary pooling: aggregates every chunk's bytes in
    O(L) while routing exact unbiased gradients into every boundary probability
    ``p_t`` (both boundaries and interior non-boundaries)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.v_proj = Linear(dim, dim, bias=False)
        self.salience = Linear(dim, 1)
        self.end_proj = Linear(dim, dim, bias=False)
        self.pool_norm = RMSNorm(dim)
        cos_f, sin_f = make_chunk_rotary_freqs(dim)
        self.register_buffer("cos_f", cos_f, persistent=False)
        self.register_buffer("sin_f", sin_f, persistent=False)

    def forward(self, h: Tensor, p: Tensor, doc_starts: Tensor) -> Tensor:
        # Continuation gate g_t = 1 - p_{t-1}, zero at t=0 and at document starts.
        g = torch.cat([p.new_zeros(p.size(0), 1), 1.0 - p[:, :-1]], dim=1)
        g = torch.where(doc_starts, g.new_zeros(()), g)
        w = F.softplus(self.salience(h).float().squeeze(-1)) + 0.1
        v = self.v_proj(h)
        pooled = causal_rotary_pool(v, w, g, self.cos_f, self.sin_f)
        return self.pool_norm(pooled) + self.end_proj(h)


class Lift(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.proj = Linear(dim, inner_dim, bias=False)
        self.norm = RMSNorm(inner_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.proj(x))


def packed_ema_chunks(
    z: Tensor,
    weight: Tensor,
    is_seg_start: Tensor,
    start_vec: Tensor,
) -> Tensor:
    """Segment-resetting chunk EMA on packed ``(1, M, D)``:

        zbar_k = P_k z_k + (1 - P_k) * (start_vec if k == 0 or is_seg_start[k] else zbar_{k-1})

    Dispatches to the exact 2-pass Triton scan on CUDA and exact PyTorch
    recurrence on CPU (zero pointer-doubling ``torch.cat`` allocations).
    """
    return segment_reset_ema(z, weight, is_seg_start, start_vec)


def deadband_compression_loss(
    p: Tensor,
    valid: Tensor,
    target: float,
    deadband: float,
    mode: str = "deadband",
    rate_lambda: float = 0.0,
    progress: float = 0.0,
    rd_warmup_frac: float = 0.05,
    rd_ramp_frac: float = 0.10,
) -> Tensor:
    """Compression budget objective:
    - ``deadband``: HiT-inspired batch-wide equality budget with a zero-grad
      deadband around ``rho = 1 / target``.
    - ``lagrangian``: pure Rate-Distortion (``rate_lambda * E[p]``), NO target N.
    - ``rd_ramp``: continuation/homotopy RD: lambda=0 during ``rd_warmup_frac``,
      linear ramp to ``rate_lambda`` over ``rd_ramp_frac``, then pure RD forever.
    - ``rd_after_warmup``: deadband only during ``rd_warmup_frac`` (prevents
      step-0 trunk starvation), then switches permanently to pure ``rate_lambda * E[p]``.
    - ``cap``: inequality-constrained budget: zero gradient whenever the batch
      hard rate is at or below ``1 / target``, restoring upward only when over.
    """
    n = valid.sum().clamp(min=1).float()
    f_s = torch.where(valid, p, p.new_zeros(())).sum().float() / n
    if mode == "lagrangian":
        return rate_lambda * f_s
    if mode == "rd_ramp":
        if progress < rd_warmup_frac:
            return p.new_zeros((), dtype=torch.float32)
        if rd_ramp_frac > 0:
            scale = min(1.0, (progress - rd_warmup_frac) / rd_ramp_frac)
        else:
            scale = 1.0
        return (rate_lambda * scale) * f_s
    if mode == "rd_after_warmup" and progress >= rd_warmup_frac:
        if rd_ramp_frac > 0:
            scale = min(1.0, (progress - rd_warmup_frac) / rd_ramp_frac)
        else:
            scale = 1.0
        return (rate_lambda * scale) * f_s
    rho = 1.0 / target
    f_h = ((p.detach() > 0.5) & valid).sum().float() / n
    diff = f_h - rho
    if mode == "cap":
        excess = diff.clamp(min=0.0)
        slope = (target * target / (target - 1.0)) * excess
        return slope * f_s
    excess = (diff.abs() - deadband).clamp(min=0.0)
    slope = (target * target / (target - 1.0)) * torch.sign(diff) * excess
    return slope * f_s


# --------------------------------------------------------------------------
# Stage & Full Model
# --------------------------------------------------------------------------


class Stage(nn.Module):
    def __init__(self, cfg: StageConfig, inner_dim: int, model_cfg: HNet3Config, is_byte_stage: bool):
        super().__init__()
        self.config = cfg
        use_fa4 = model_cfg.attn_backend == "fa4"
        self.encoder = Stack(cfg.encoder_stack, cfg.encoder, use_fa4=use_fa4)
        self.router = UnaryDeltaRouter(cfg.dim, cfg.target, model_cfg.logit_cap)
        self.pool_gate = Linear(cfg.dim, 1) if model_cfg.decouple_pool_gate else None
        self.ema_gate = Linear(cfg.dim, 1) if model_cfg.decouple_ema_gate else None
        self.voi_head = VoIRegressor(cfg.dim) if (is_byte_stage and model_cfg.voi_mode == "regress") else None
        self.entropy_head = EntropyPriorHead(cfg.dim) if (is_byte_stage and model_cfg.entropy_prior > 0) else None
        self.pool = RotarySoftChunkPool(cfg.dim)
        self.lift = Lift(cfg.dim, inner_dim)
        self.start = nn.Parameter(torch.zeros(inner_dim))
        self.route_norm = RMSNorm(inner_dim)
        self.skip_proj = Linear(cfg.dim, cfg.dim, bias=False)
        self.decoder = FiLMDecoder(cfg.decoder_stack, cfg.decoder, inner_dim, film=model_cfg.film_decoder)


@dataclass
class PackedLayout:
    end_pos: Tensor  # (M_cap,) flat indices into (B*L)
    valid_slot: Tensor  # (M_cap,) bool
    chunk_doc_id: Tensor  # (M_cap,) long
    is_seg_start: Tensor  # (M_cap,) bool
    cu_seqlens: Tensor  # (num_segs + 1,) int64
    cu_seqlens_cpu: Tensor  # (num_segs + 1,) int64 on CPU
    cu_seqlens_i32: Tensor  # (num_segs + 1,) int32 for FA4 varlen
    pos_in_doc: Tensor  # (1, M_cap) long
    route_flat: Tensor  # (B*L,) long indexing [start, chunk_0, ..., chunk_{M_cap-1}]
    capacity: int
    total_chunks: int


@dataclass
class StageTrace:
    p: Tensor  # (B, L) detached
    ends: Tensor  # (B, L) bool
    natural: Tensor  # (B, L) bool
    valid: Tensor  # (B, L) bool
    capacity: int
    total_chunks: int
    length: int
    doc_starts: Tensor  # (B, L) bool


def pack_chunks(
    ends: Tensor,
    doc_starts: Tensor,
    max_total: int,
) -> PackedLayout:
    """Pack selected positions across ``(B, L)`` into one flat static-grid
    sequence ``(1, M_cap)`` with exact row + document isolation."""
    B, L = ends.shape
    device = ends.device
    flat_ends = ends.flatten()
    flat_doc_starts = doc_starts.flatten().clone()
    # Every row start is always a segment boundary.
    flat_doc_starts[::L] = True
    flat_doc_id = flat_doc_starts.long().cumsum(0) - 1

    end_pos_real = flat_ends.nonzero(as_tuple=False).squeeze(-1)
    total_chunks = int(end_pos_real.numel())
    grid = packed_capacity_grid(max_total)
    capacity = next((c for c in grid if c >= max(total_chunks, 1)), grid[-1])

    valid_slot = torch.arange(capacity, device=device) < total_chunks
    if total_chunks < capacity:
        pad_n = capacity - total_chunks
        end_pos = torch.cat([end_pos_real, end_pos_real.new_zeros(pad_n)])
    else:
        end_pos = end_pos_real[:capacity]

    pad_doc = (flat_doc_id[-1:] + 1).expand(capacity)
    chunk_doc_id = torch.where(valid_slot, flat_doc_id[end_pos], pad_doc)
    is_seg_start = torch.ones(capacity, dtype=torch.bool, device=device)
    if capacity > 1:
        is_seg_start[1:] = chunk_doc_id[1:] != chunk_doc_id[:-1]

    starts = is_seg_start.nonzero(as_tuple=False).squeeze(-1)
    cu_seqlens = torch.cat([starts, starts.new_tensor([capacity])]).to(torch.int64)
    cu_seqlens_cpu = cu_seqlens.cpu()
    cu_seqlens_i32 = cu_seqlens.to(torch.int32)

    # Local within-document chunk position for packed Rotary (Stage 1 local attn)
    seg_idx = is_seg_start.long().cumsum(0) - 1
    seg_start_pos = starts[seg_idx]
    pos_in_doc = (torch.arange(capacity, device=device) - seg_start_pos).unsqueeze(0)

    # Unpack route_flat: index into [start, chunk_0, ..., chunk_{M_cap-1}]
    # Isolated to the exact same document!
    chunk_idx_plus1 = flat_ends.long().cumsum(0)
    cand = (chunk_idx_plus1 - 1).clamp(min=0, max=capacity - 1)
    same_doc = (chunk_idx_plus1 > 0) & (chunk_idx_plus1 <= total_chunks) & (chunk_doc_id[cand] == flat_doc_id)
    route_flat = torch.where(same_doc, chunk_idx_plus1, chunk_idx_plus1.new_zeros(()))

    return PackedLayout(
        end_pos=end_pos,
        valid_slot=valid_slot,
        chunk_doc_id=chunk_doc_id,
        is_seg_start=is_seg_start,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cu_seqlens_i32=cu_seqlens_i32,
        pos_in_doc=pos_in_doc,
        route_flat=route_flat,
        capacity=capacity,
        total_chunks=total_chunks,
    )


class HNet3(nn.Module):
    def __init__(self, config: HNet3Config):
        super().__init__()
        self.config = config
        d0 = config.stages[0].dim
        self.embed = EngramByteEmbed(d0, config.engram_orders, config.engram_buckets, config.engram_dim)
        dims = [s.dim for s in config.stages] + [config.main.dim]
        self.stages = nn.ModuleList(
            Stage(s, dims[i + 1], config, is_byte_stage=(i == 0))
            for i, s in enumerate(config.stages)
        )
        self.main = Stack(config.main.stack, config.main.layout, use_fa4=(config.attn_backend == "fa4"))
        self.head = Linear(d0, BYTE_VOCAB)
        self.trie_readout = (
            TriePrefixReadout(
                dims[1],
                config.trie_orders,
                config.trie_buckets,
                config.trie_order_buckets,
                config.trie_dim,
            )
            if config.trie_orders
            else None
        )
        self.chunk_memory = (
            ChunkWordMemory(config.chunk_mem_bits, dims[1], config.chunk_mem_hashes, config.chunk_mem_dim)
            if config.chunk_mem_bits
            else None
        )
        self.chunk_trie = (
            ChunkPrefixReadout(
                config.chunk_trie_bits,
                dims[1],
                config.chunk_trie_dim,
                config.prev_chunk_bits,
                config.prev_chunk_dim,
            )
            if config.chunk_trie_bits
            else None
        )
        # Training-only Next-Chunk Multi-Byte MTP heads directly on main trunk z_k (0 inference FLOPs)
        self.mtp_heads = (
            Linear(config.main.dim, config.mtp_bytes * BYTE_VOCAB, bias=False)
            if config.mtp_bytes > 0
            else None
        )
        # Training-only Chunk-Level NextLat dynamics + 257-way anchored readout (0 inference FLOPs)
        self.nextlat_dyn = (
            NextLatDynamicsModel(config.main.dim, proj_factor=config.nextlat_proj_factor)
            if config.nextlat_weight > 0
            else None
        )
        self.nextlat_head = Linear(config.main.dim, BYTE_VOCAB, bias=False) if config.nextlat_weight > 0 else None
        # Content-addressed associative memory on main trunk z_k (e.g. 256^2 or 4x128^2 = 65,536 slots)
        self.mid_pkm = (
            ProductKeyMemory(
                config.main.dim,
                config.pkm_n_sub,
                config.pkm_key_dim,
                config.pkm_val_dim,
                config.pkm_top_k,
                config.pkm_heads,
                values_fp32=config.pkm_values_fp32,
            )
            if (config.pkm_n_sub > 0 and config.pkm_placement == "both")
            else None
        )
        self.pkm = (
            ProductKeyMemory(
                config.main.dim,
                config.pkm_n_sub,
                config.pkm_key_dim,
                config.pkm_val_dim,
                config.pkm_top_k,
                config.pkm_heads,
                values_fp32=config.pkm_values_fp32,
            )
            if config.pkm_n_sub > 0
            else None
        )
        # Optional byte-level Product-Key Memory directly before `self.head` (0 chunking dependence!)
        self.dec_pkm = (
            ProductKeyMemory(
                dims[0],
                config.dec_pkm_n_sub,
                config.dec_pkm_key_dim,
                config.dec_pkm_val_dim,
                config.dec_pkm_top_k,
                config.dec_pkm_heads,
                values_fp32=config.pkm_values_fp32,
                logit_out=(BYTE_VOCAB if config.dec_pkm_logit_out else 0),
            )
            if config.dec_pkm_n_sub > 0
            else None
        )
        # Training-only Chunk-Level InfoNCE heads (0 inference FLOPs!)
        self.chunk_infonce_q = (
            Linear(config.main.dim, config.chunk_infonce_dim, bias=False)
            if config.chunk_infonce_weight > 0.0
            else None
        )
        self.chunk_infonce_k = (
            Linear(config.main.dim, config.chunk_infonce_dim, bias=False)
            if config.chunk_infonce_weight > 0.0
            else None
        )
        self._last_infonce_loss: Tensor | None = None
        self.register_buffer("voi_tau", torch.zeros(()), persistent=(config.voi_weight > 0 and config.voi_mode in ("none", "nextlat")))
        # Persisted phase flag so standalone eval/benchmark of a trained voi_mode="regress"
        # checkpoint always uses voi_head > voi_lambda instead of the frozen warmup router.
        self.register_buffer("voi_active_flag", torch.zeros((), dtype=torch.bool), persistent=(config.voi_mode == "regress"))
        self._max_ngram_order = max(config.engram_orders + config.trie_orders, default=0)
        self.powers: dict[int, Tensor] = {}

        self.aux_scale = 1.0  # compression + optional entropy loss scaled internally
        self.aux_report = None
        self.last_stats: dict[str, Tensor] = {}
        self.collect_stats = True
        self.last_trace: list[StageTrace] = []

        # Dynamic training-schedule knobs updated once per step in `arrange_step`
        self._train_progress: float = 0.0
        self._gumbel_tau_cur: float = config.gumbel_tau
        self._entropy_prior_cur: float = config.entropy_prior
        self._voi_call_idx: int = 0
        self._voi_row_cursor: int = 0
        self._last_voi_stats: dict[str, Tensor] = {}

        self.masks: dict[tuple[int, int], BlockMask | Tensor] = {}
        self.compiled: dict[object, object] = {}
        self._compile = False
        self._graphs: set[tuple] = set()

    def set_progress(self, progress: float) -> None:
        """Update annealed schedules from step fraction in ``[0, 1]``."""
        self._train_progress = float(max(0.0, min(1.0, progress)))
        if self.config.gumbel_tau > 0 and self.config.gumbel_anneal_frac > 0:
            frac = max(0.0, 1.0 - self._train_progress / self.config.gumbel_anneal_frac)
            self._gumbel_tau_cur = self.config.gumbel_tau * frac
        else:
            self._gumbel_tau_cur = 0.0
        if self.config.entropy_prior > 0 and self.config.entropy_anneal_frac > 0:
            frac = max(0.0, 1.0 - self._train_progress / self.config.entropy_anneal_frac)
            self._entropy_prior_cur = self.config.entropy_prior * frac
        else:
            self._entropy_prior_cur = 0.0

    def effective_target(self, s: int) -> float:
        base = self.config.stages[s].target
        if s >= 1 and self.training and self.config.stage1_warmup_frac > 0:
            frac = min(1.0, self._train_progress / self.config.stage1_warmup_frac)
            # Ramp Stage-1 compression smoothly from 1.25 -> target while Stage 0 settles
            return 1.25 + (base - 1.25) * frac
        return base

    # -- compilation --------------------------------------------------------

    def compile_parts(self) -> None:
        import torch._dynamo.config as dynamo_config

        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, RECOMPILE_LIMIT)
        dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, RECOMPILE_LIMIT)
        dynamo_config.fail_on_recompile_limit_hit = True
        self._compile = True
        self.compiled[("embed",)] = torch.compile(self.embed, dynamic=False)
        for s, stage in enumerate(self.stages):
            self.compiled[("encoder", s)] = torch.compile(stage.encoder, dynamic=False)
            self.compiled[("router", s)] = torch.compile(stage.router, dynamic=False)
            self.compiled[("lift", s)] = torch.compile(stage.lift, dynamic=False)
            self.compiled[("decoder", s)] = torch.compile(stage.decoder, dynamic=False)
            if stage.entropy_head is not None:
                self.compiled[("entropy_loss", s)] = torch.compile(stage.entropy_head.loss, dynamic=False)
        self.compiled[("main",)] = torch.compile(self.main, dynamic=False)
        self.compiled[("readout",)] = torch.compile(self.readout, dynamic=False)
        if self.chunk_memory is not None:
            self.compiled[("chunk_memory",)] = torch.compile(self.chunk_memory, dynamic=False)
        if self.pkm is not None:
            self.compiled[("pkm",)] = torch.compile(self.pkm, dynamic=False)
        if self.mid_pkm is not None:
            self.compiled[("mid_pkm",)] = torch.compile(self.mid_pkm, dynamic=False)
        if self.pkm is not None and self.config.pkm_placement in ("mid", "both"):
            mid = len(self.main.blocks) // 2
            end = len(self.main.blocks)

            def _main_lo(*args):
                return self.main.forward_range(*args, start=0, end=mid, apply_final_norm=False)

            def _main_hi(*args):
                return self.main.forward_range(*args, start=mid, end=end, apply_final_norm=True)

            self.compiled[("main_lo",)] = torch.compile(_main_lo, dynamic=False)
            self.compiled[("main_hi",)] = torch.compile(_main_hi, dynamic=False)

    def graphs_compiled(self) -> int:
        return len(self._graphs)

    @staticmethod
    def grad_group(name: str) -> str:
        return ".".join(name.split(".")[:3]) if name.startswith("stages.") else name.split(".")[0]

    def part(self, key: tuple, length: int, default):
        if not self._compile:
            return default
        self._graphs.add((*key, length, torch.is_grad_enabled()))
        return self.compiled[key]

    def prepare(self, device, lengths: tuple[int, ...] = ()) -> None:
        for length in {self.config.seq_len, *lengths}:
            self.window_mask_for(self.stages[0].encoder, length, device)
            self.window_mask_for(self.stages[0].decoder, length, device)

    def window_mask_for(self, stack: Stack, length: int, device) -> BlockMask | Tensor | None:
        if not stack.windowed:
            return None
        key = (stack.window, length)
        if key not in self.masks:
            self.masks[key] = build_window_mask(length, stack.window, device)
        return self.masks[key]

    # -- forward ------------------------------------------------------------

    def stage_slots(self, s: int, row_length: int) -> int:
        length = row_length
        for _ in range(s + 1):
            length = chunk_slots(length, self.config.max_chunk_fraction)
        return length

    def powers_for(self, length: int, device) -> Tensor:
        key = (length, str(device))
        if key not in self.powers:
            self.powers[key] = prefix_powers(length, device)
        return self.powers[key]

    def readout(
        self,
        out: Tensor,
        targets: Tensor,
        routed_inner: Tensor | None,
        inputs: Tensor | None,
        prefix_ids: Tensor | None = None,
        raw_hashes: Tensor | None = None,
        prev_ids: Tensor | None = None,
    ) -> Tensor:
        dec_pkm_logits: Tensor | None = None
        if self.dec_pkm is not None:
            if self.dec_pkm.logit_out > 0:
                dec_pkm_logits = self.dec_pkm(out)
            else:
                out = self.dec_pkm(out)
        logits = self.head(out)
        if dec_pkm_logits is not None:
            logits = logits.float() + dec_pkm_logits
        if self.trie_readout is not None and routed_inner is not None and inputs is not None:
            logits = logits + self.trie_readout(routed_inner, inputs, raw_hashes)
        if self.chunk_trie is not None and routed_inner is not None and prefix_ids is not None:
            logits = logits + self.chunk_trie(routed_inner, prefix_ids, prev_ids)
        logits = softcap(logits.float())
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none", ignore_index=-100).view_as(targets)

    def _chunk_infonce_loss(
        self,
        z_inner: Tensor,
        lifted: Tensor,
        layout: PackedLayout,
        chunk_hashes: Tensor,
        max_pairs: int = 1024,
    ) -> Tensor:
        """Training-only atomic next-chunk InfoNCE loss (0 inference FLOPs).

        Pairs every valid same-document chunk transition ``(k, k+1)`` and asks
        ``z_inner[0, k]`` to retrieve ``stopgrad(lifted[0, k+1])`` from the
        batch pool while masking identical-string false negatives via
        ``chunk_hashes``.
        """
        M = layout.capacity
        if M < 2 or self.chunk_infonce_q is None or self.chunk_infonce_k is None:
            return z_inner.new_zeros((), dtype=torch.float32)
        pair_ok = layout.valid_slot[:-1] & layout.valid_slot[1:] & (~layout.is_seg_start[1:])
        idx = pair_ok.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            return z_inner.new_zeros((), dtype=torch.float32)
        if idx.numel() > max_pairs:
            perm = torch.randperm(idx.numel(), device=idx.device)[:max_pairs]
            idx = idx[perm]
        q = F.normalize(self.chunk_infonce_q(z_inner[0, idx]).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.chunk_infonce_k(lifted[0, idx + 1].detach()).float(), dim=-1, eps=1e-6)
        sim = (q @ k.T) / self.config.chunk_infonce_temp
        # Mask duplicate chunk strings (same 64-bit hash) so common words aren't false negatives.
        h = chunk_hashes[idx + 1]
        same_h = h[:, None] == h[None, :]
        eye = torch.eye(idx.numel(), dtype=torch.bool, device=sim.device)
        sim = sim.masked_fill(same_h & (~eye), -1e9)
        targets = torch.arange(idx.numel(), device=sim.device)
        loss = F.cross_entropy(sim, targets)
        self._last_infonce_loss = loss.detach()
        return loss

    def _next_chunk_mtp_loss(
        self,
        z_inner: Tensor,
        layout: PackedLayout,
        inputs: Tensor,
        valid: Tensor,
    ) -> Tensor:
        """Training-only direct next-chunk multi-byte lookahead loss on main trunk ``z_k``.

        For every valid chunk pair ``(k, k+1)`` inside the same document, head ``j``
        predicts byte ``j`` of chunk ``k+1`` from ``z_inner[0, k]``. Strictly causal
        and skipped completely at inference (0 inference FLOPs).
        """
        K = self.config.mtp_bytes
        M = layout.capacity
        if M < 2 or self.mtp_heads is None:
            return z_inner.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            flat_inputs = inputs.flatten()
            BL = flat_inputs.numel()
            ep_k = layout.end_pos[:-1]
            ep_next = layout.end_pos[1:]
            same_doc = (
                layout.valid_slot[:-1]
                & layout.valid_slot[1:]
                & (layout.chunk_doc_id[:-1] == layout.chunk_doc_id[1:])
                & (ep_next > ep_k)
            )
            next_len = ep_next - ep_k
            # Targets shape: (M-1, K), -100 where masked
            offs = torch.arange(1, K + 1, device=inputs.device)[None, :]  # 1..K
            pos = ep_k[:, None] + offs
            valid_pos = same_doc[:, None] & (offs <= next_len[:, None]) & (pos < BL)
            valid_src = valid.flatten()[(pos - 1).clamp(min=0, max=BL - 1)]
            tgt = flat_inputs[pos.clamp(max=BL - 1)]
            valid_tgt = valid_pos & valid_src & (tgt != BYTE_EOT) & (tgt >= 0) & (tgt < BYTE_VOCAB)
            tgt = torch.where(valid_tgt, tgt, tgt.new_full((), -100))
        n_valid = valid_tgt.sum().clamp(min=1).float()
        logits = softcap(self.mtp_heads(z_inner[0, :-1]).float()).view(M - 1, K, BYTE_VOCAB)
        nll = F.cross_entropy(logits.reshape(-1, BYTE_VOCAB), tgt.reshape(-1), reduction="sum", ignore_index=-100)
        return nll / n_valid

    def _chunk_nextlat_loss(
        self,
        z_inner: Tensor,
        lifted: Tensor,
        layout: PackedLayout,
        inputs: Tensor,
        valid: Tensor,
        p_flat: Tensor | None = None,
    ) -> Tensor:
        """Training-only Chunk-Level NextLat loss (0 inference FLOPs, 257-way KL):

        Predicts ``z_{k+1}.detach()`` from ``(z_k, lifted[k+1].detach())`` via the
        official residual ``NextLatDynamicsModel``, supervised by:
        1. Scale-invariant cosine hidden matching (prevents MSE scale collapse).
        2. 257-way functional KL through ``nextlat_head`` (200x cheaper than 50k KL).
        3. Anchor CE on ``nextlat_head(z_{k+1})`` predicting the real first byte
           of chunk ``k+2`` (so ``nextlat_head`` cannot collapse to uniform).
        """
        M = layout.capacity
        if M < 2 or self.nextlat_dyn is None or self.nextlat_head is None:
            return z_inner.new_zeros((), dtype=torch.float32)
        same_doc = (
            layout.valid_slot[:-1]
            & layout.valid_slot[1:]
            & (layout.chunk_doc_id[:-1] == layout.chunk_doc_id[1:])
        )
        if not bool(same_doc.any()):
            return z_inner.new_zeros((), dtype=torch.float32)
        z_k = z_inner[0, :-1]
        e_next = lifted[0, 1:].detach().type_as(z_k)
        z_tgt = z_inner[0, 1:].detach()
        z_pred = self.nextlat_dyn(z_k, e_next)

        # 1. Scale-invariant cosine hidden matching
        mask_f = same_doc.float()
        n_pairs = mask_f.sum().clamp(min=1.0)
        cos_err = 1.0 - F.cosine_similarity(z_pred.float(), z_tgt.float(), dim=-1)
        cos_loss = (cos_err * mask_f).sum() / n_pairs

        # 2. Functional 257-way KL (teacher detached)
        logits_t_raw = softcap(self.nextlat_head(z_tgt).float())
        logits_s = softcap(self.nextlat_head(z_pred).float())
        logp_t = F.log_softmax(logits_t_raw.detach(), dim=-1)
        logp_s = F.log_softmax(logits_s, dim=-1)
        kl_per = (logp_t.exp() * (logp_t - logp_s)).sum(-1)
        kl_loss = (kl_per * mask_f).sum() / n_pairs

        # 3. Anchor CE on nextlat_head(z_tgt) predicting byte 0 of chunk k+2 (strictly causal for z_{k+1})
        with torch.no_grad():
            flat_inputs = inputs.flatten()
            flat_valid = valid.flatten()
            BL = flat_inputs.numel()
            pos = layout.end_pos[1:] + 1  # byte right after chunk k+1 ends
            in_bounds = pos < BL
            pos_c = pos.clamp(max=BL - 1)
            tgt_b = flat_inputs[pos_c]
            has_next = in_bounds & flat_valid[layout.end_pos[1:].clamp(max=BL - 1)] & (tgt_b != BYTE_EOT) & (tgt_b >= 0) & (tgt_b < BYTE_VOCAB)
            # Only anchor when chunk k+1 is strictly inside the same doc as k+2 (or non-EOT next byte)
            if M >= 3:
                same_next = torch.zeros_like(same_doc)
                same_next[:-1] = layout.valid_slot[1:-1] & layout.valid_slot[2:] & (layout.chunk_doc_id[1:-1] == layout.chunk_doc_id[2:])
                has_next = has_next & same_next
            else:
                has_next = torch.zeros_like(same_doc)
            has_next = has_next & same_doc
            tgt_b = torch.where(has_next, tgt_b, tgt_b.new_full((), -100))
        ce_loss = F.cross_entropy(logits_t_raw, tgt_b, ignore_index=-100)
        if not torch.isfinite(ce_loss):
            ce_loss = z_inner.new_zeros((), dtype=torch.float32)

        total = self.config.nextlat_weight * (
            self.config.nextlat_cos_weight * cos_loss + self.config.nextlat_kl_weight * kl_loss + ce_loss
        )

        # 4. Counterfactual Value-of-Information (VoI) routing:
        #    voi = NLL(next_byte_0 | z_k) - NLL(next_byte_0 | z_{k+1})
        #    Normalized per VALID BYTE (exact nats/byte units; eliminates N_bar runaway!).
        #    Self-gated wakeup: active=0 while median voi_tau <= 0.05 nats (zero noise
        #    downward sign under AdamW before trunk learns!), ramping smoothly 0 -> 1 over
        #    [0.05, 0.10] nats. Tau is capped at voi_tau_cap (no moving-quantile ratchet).
        if self.config.voi_weight > 0 and p_flat is not None and bool(has_next.any()):
            with torch.no_grad():
                logits_skip = softcap(self.nextlat_head(z_k.detach()).float())
                nll_skip = F.cross_entropy(logits_skip, tgt_b, reduction="none", ignore_index=-100)
                nll_upd = F.cross_entropy(logits_t_raw.detach(), tgt_b, reduction="none", ignore_index=-100)
                voi = nll_skip - nll_upd
                valid_voi = has_next & torch.isfinite(voi)
                if bool(valid_voi.any()):
                    q_val = torch.quantile(voi[valid_voi].float(), self.config.voi_quantile)
                    if bool(torch.isfinite(q_val)):
                        self.voi_tau.lerp_(q_val.to(self.voi_tau.dtype), 0.005)
                tau_raw = self.voi_tau.float()
                active = ((tau_raw - 0.05) / 0.05).clamp(0.0, 1.0)
                tau = tau_raw.clamp(0.0, self.config.voi_tau_cap)
                waste = active * F.relu(tau - voi) * valid_voi.float()
            p_upd = p_flat[layout.end_pos[1:]]
            voi_loss = (waste * p_upd.float()).sum() / valid.float().sum().clamp(min=1.0)
            total = total + self.config.voi_weight * voi_loss

        return total

    def _voi_regress_loss(
        self,
        inputs: Tensor,
        targets: Tensor,
        valid: Tensor,
        raw_hashes: Tensor | None,
        nll_base: Tensor,
        voi_ctx: tuple,
    ) -> Tensor:
        """Train `stage.voi_head` on exact H-byte full-pipeline counterfactual probes."""
        h, doc_starts, ends, pool_p, ema_p, v_pred = voi_ctx
        stage = self.stages[0]
        B, L, _ = h.shape
        r = min(self.config.voi_probe_rows, B)
        start_r = self._voi_row_cursor % B
        self._voi_row_cursor = (start_r + r) % B
        row_idx = [(start_r + i) % B for i in range(r)]
        rs = torch.tensor(row_idx, device=h.device, dtype=torch.long)

        in_p = inputs.index_select(0, rs)
        tg_p = targets.index_select(0, rs)
        val_p = valid.index_select(0, rs)
        ds_p = doc_starts.index_select(0, rs)
        ends_p = ends.index_select(0, rs)
        h_p = h.index_select(0, rs).detach()
        pool_p_p = pool_p.index_select(0, rs).detach()
        ema_p_p = ema_p.index_select(0, rs).detach()
        nll_cur_p = nll_base.index_select(0, rs).detach().float()
        rh_p = raw_hashes.index_select(1, rs) if raw_hashes is not None else None

        probe_seq = self._voi_call_idx // self.config.voi_probe_every
        do_shift = self.config.voi_shift_prob > 0.0 and (probe_seq % 2 == 1 if self.config.voi_shift_prob == 0.5 else float(torch.rand(()).item()) < self.config.voi_shift_prob)
        if do_shift:
            b_i, t_src, t_dst = sample_disjoint_shift_probes(
                ends_p, val_p, ds_p, self.config.voi_horizon, self.config.voi_spacing, pre_window=16
            )
            if b_i.numel() == 0:
                return v_pred.sum() * 0.0
            t_start = torch.minimum(t_src, t_dst)
            is_fired = torch.ones(b_i.numel(), dtype=torch.bool, device=h.device)
        else:
            b_i, t_i, is_fired = sample_disjoint_probes(
                ends_p, val_p, self.config.voi_horizon, self.config.voi_spacing, pre_window=16
            )
            if b_i.numel() == 0:
                return v_pred.sum() * 0.0
            t_start = t_i

        # Run exact no_grad full-pipeline counterfactual (single flip OR paired 10<->01 shift).
        with torch.no_grad():
            flip_mask = torch.zeros_like(ends_p)
            if do_shift:
                flip_mask[b_i, t_src] = True
                flip_mask[b_i, t_dst] = True
            else:
                flip_mask[b_i, t_i] = True
            ends_cf = ends_p ^ flip_mask
            limit_cf = self.stage_slots(0, L)
            ends_cf = ends_cf & (ends_cf.long().cumsum(1) <= limit_cf)
            pool_cf = pool_p_p if stage.pool_gate is not None else torch.where(flip_mask, ends_cf.float(), pool_p_p)
            ema_cf = ema_p_p if stage.ema_gate is not None else torch.where(flip_mask, ends_cf.float(), ema_p_p)

            pooled_cf = stage.pool(h_p, pool_cf, ds_p)
            layout_cf = pack_chunks(ends_cf, ds_p, r * limit_cf)
            selected_cf = pooled_cf.flatten(0, 1)[layout_cf.end_pos].unsqueeze(0)
            selected_cf = selected_cf * layout_cf.valid_slot[None, :, None].type_as(selected_cf)
            lifted_cf = stage.lift(selected_cf)

            prefix_ids_cf = None
            prev_ids_cf = None
            if self.chunk_memory is not None or self.chunk_trie is not None:
                seg_ends_cf = ends_cf | (in_p == BYTE_EOT)
                strings_cf = block_prefix_hash(in_p, seg_ends_cf, self.powers_for(L, in_p.device))
                if self.chunk_memory is not None:
                    chunk_ids_cf = self.chunk_memory.ids_from_strings(strings_cf.flatten()[layout_cf.end_pos], layout_cf.valid_slot)
                    lifted_cf = self.chunk_memory(lifted_cf, chunk_ids_cf)
                if self.chunk_trie is not None:
                    prefix_ids_cf = torch.where(seg_ends_cf, strings_cf.new_zeros(()), hash_bucket(strings_cf, self.chunk_trie.bits))
                    if self.chunk_trie.prev_out is not None:
                        prev_ids_cf = torch.where(
                            seg_ends_cf & (in_p != BYTE_EOT),
                            hash_bucket(strings_cf, self.chunk_trie.prev_bits),
                            strings_cf.new_zeros(()),
                        )

            use_fa4_cf = self.main.use_fa4 and lifted_cf.is_cuda
            main_local = build_doc_block_mask(layout_cf.chunk_doc_id, window=self.main.window) if (self.main.windowed and not use_fa4_cf) else None
            main_global = build_doc_block_mask(layout_cf.chunk_doc_id) if (self.main.has_global and not use_fa4_cf) else None
            z_cf = self.main(
                lifted_cf, main_local, main_global,
                layout_cf.cu_seqlens, layout_cf.cu_seqlens_cpu, layout_cf.pos_in_doc, layout_cf.cu_seqlens_i32,
            )
            if self.pkm is not None:
                z_cf = self.pkm(z_cf, layout_cf.valid_slot)
            weight_cf = torch.where(layout_cf.valid_slot, ema_cf.flatten()[layout_cf.end_pos], ema_cf.new_ones(layout_cf.capacity)).unsqueeze(0)
            z_ema_cf = packed_ema_chunks(z_cf, weight_cf, layout_cf.is_seg_start, stage.start)
            table_cf = torch.cat([stage.start.type_as(z_ema_cf).view(1, 1, -1), z_ema_cf], dim=1).squeeze(0)
            routed_cf = stage.route_norm(table_cf[layout_cf.route_flat].view(r, L, -1))
            dec_in_cf = h_p + stage.skip_proj(h_p)
            dec_local = self.window_mask_for(stage.decoder, L, h_p.device)
            out_cf = stage.decoder(dec_in_cf, routed_cf, dec_local, None, None, None, None)
            nll_cf = self.readout(out_cf, tg_p, routed_cf, in_p, prefix_ids_cf, rh_p, prev_ids_cf).float()

            diff = torch.where(val_p, nll_cf - nll_cur_p, 0.0)
            doc_id_p = ds_p.long().cumsum(-1)
            H = min(self.config.voi_horizon, max(1, L - 1))
            offs = torch.arange(H, device=h.device, dtype=torch.long)  # [0, H)
            fut = (t_start[:, None] + offs[None, :]).clamp(max=L - 1)
            in_bounds = (t_start[:, None] + offs[None, :]) < L
            same_doc = (doc_id_p[b_i[:, None], fut] == doc_id_p[b_i, t_start][:, None]) & in_bounds & val_p[b_i[:, None], fut]
            raw_sum = torch.where(same_doc, diff[b_i[:, None], fut], 0.0).sum(dim=-1)

            # Pre-flip 16-byte baseline drift subtraction (cancels any tiny cross-flip main ripple).
            pre_offs = torch.arange(1, 17, device=h.device, dtype=torch.long)
            pre = (t_start[:, None] - pre_offs[None, :]).clamp(min=0)
            pre_ok = (t_start[:, None] >= pre_offs[None, :]) & (doc_id_p[b_i[:, None], pre] == doc_id_p[b_i, t_start][:, None]) & val_p[b_i[:, None], pre]
            pre_cnt = pre_ok.float().sum(dim=-1).clamp(min=1.0)
            drift_rate = torch.where(pre_ok, diff[b_i[:, None], pre], 0.0).sum(dim=-1) / pre_cnt
            drift_rate = torch.where(pre_ok.any(dim=-1), drift_rate, drift_rate.new_zeros(()))
            span_len = same_doc.float().sum(dim=-1)

            if do_shift:
                # diff = nll_new - nll_old, so -(raw_sum - drift) = D(old at t_src) - D(new at t_dst)
                # = V(t_dst) - V(t_src) identically (breaks The c|at -> The |cat Nash trap!).
                voi_tgt = (-(raw_sum - drift_rate * span_len)).clamp(-self.config.voi_clip, self.config.voi_clip)
            else:
                s_sign = torch.where(is_fired, diff.new_ones(()), -diff.new_ones(()))
                voi_tgt = (s_sign * (raw_sum - drift_rate * span_len)).clamp(-self.config.voi_clip, self.config.voi_clip)
            finite_ok = torch.isfinite(voi_tgt)

        vp_rs = v_pred.index_select(0, rs)
        if do_shift:
            v_sel = vp_rs[b_i, t_dst] - vp_rs[b_i, t_src]
        else:
            v_sel = vp_rs[b_i, t_i]
        ok = finite_ok & torch.isfinite(v_sel)
        if not bool(ok.any()):
            return v_pred.sum() * 0.0
        if self.config.voi_loss == "mse":
            loss = F.mse_loss(v_sel[ok], voi_tgt[ok])
        else:
            loss = F.smooth_l1_loss(v_sel[ok], voi_tgt[ok], beta=1.0)

        with torch.no_grad():
            vp = v_sel[ok].float()
            vt = voi_tgt[ok].float()
            vm = vp - vp.mean()
            tm = vt - vt.mean()
            den = vm.norm() * tm.norm()
            corr = (vm @ tm) / den if den > 1e-8 else vp.new_zeros(())
            if do_shift:
                self._last_voi_stats = {
                    **self._last_voi_stats,
                    "voi_shift_mae": (vp - vt).abs().mean(),
                    "voi_shift_corr": corr,
                    "voi_shift_drift": drift_rate[finite_ok].abs().mean(),
                    "voi_shift_gain": vt.mean(),
                }
            else:
                fm = is_fired[ok]
                self._last_voi_stats = {
                    **self._last_voi_stats,
                    "voi_mae": (vp - vt).abs().mean(),
                    "voi_corr": corr,
                    "voi_pre_flip_drift": drift_rate[finite_ok].abs().mean(),
                    "voi_true_fire": vt[fm].mean() if bool(fm.any()) else vt.new_zeros(()),
                    "voi_true_unfire": vt[~fm].mean() if bool((~fm).any()) else vt.new_zeros(()),
                    "voi_pred_fire": vp[fm].mean() if bool(fm.any()) else vp.new_zeros(()),
                    "voi_pred_unfire": vp[~fm].mean() if bool((~fm).any()) else vp.new_zeros(()),
                }
        # Normalize per valid byte (matches forward() aux * valid.float() scaling).
        return self.config.voi_weight * loss / valid.float().sum().clamp(min=1.0) * 1024.0

    def _run_stage(
        self,
        s: int,
        x: Tensor,
        valid: Tensor,
        doc_starts: Tensor,
        inputs: Tensor,
        row_length: int,
        orig_batch: int,
        ablate_global: bool,
        boundaries,
        cu_seqlens: Tensor | None = None,
        cu_seqlens_cpu: Tensor | None = None,
        pos_in_doc: Tensor | None = None,
        doc_id_packed: Tensor | None = None,
        cu_seqlens_i32: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, tuple | None]:
        stage = self.stages[s]
        B, L, _ = x.shape

        # 1. Stage encoder
        if s == 0:
            enc_local = self.window_mask_for(stage.encoder, L, x.device)
            enc_global = None
        else:
            enc_local = build_doc_block_mask(doc_id_packed, window=stage.encoder.window) if stage.encoder.windowed else None
            enc_global = (
                build_doc_block_mask(doc_id_packed)
                if (stage.encoder.has_global and not (stage.encoder.use_fa4 and x.is_cuda))
                else None
            )
        h = self.part(("encoder", s), L, stage.encoder)(
            x, enc_local, enc_global, cu_seqlens, cu_seqlens_cpu, pos_in_doc, cu_seqlens_i32
        )

        # 2. Non-lazy UnaryDeltaRouter (+ optional annealed entropy prior on Stage 0)
        logits = self.part(("router", s), L, stage.router)(h, doc_starts)
        aux = h.new_zeros((), dtype=torch.float32)
        if stage.entropy_head is not None:
            if self.training:
                aux = aux + self.part(("entropy_loss", s), L, stage.entropy_head.loss)(h, inputs, valid)
            if self._entropy_prior_cur > 0 and self.training:
                logits = logits + self._entropy_prior_cur * stage.entropy_head.prior_zscore(h)
        p = torch.sigmoid(logits)

        # Compression budget loss (deadband / lagrangian / homotopy RD / cap).
        # In voi_mode="regress", deadband holds trunk alive during voi_warmup_frac while
        # V_phi trains in shadow mode; after warmup, trigger switches to V_phi > voi_lambda
        # with comp=0 forever (zero target N, zero soft-shrinkage cheating!).
        if self.training and s == 0 and self.config.voi_mode == "regress" and self._train_progress >= self.config.voi_warmup_frac:
            self.voi_active_flag.fill_(True)
        voi_use_head = (
            s == 0
            and not ablate_global
            and self.config.voi_mode == "regress"
            and stage.voi_head is not None
            and (self._train_progress >= self.config.voi_warmup_frac or bool(self.voi_active_flag.item()))
        )
        if not voi_use_head:
            target_s = self.effective_target(s)
            comp = deadband_compression_loss(
                p, valid, target_s, self.config.ratio_deadband,
                mode=self.config.ratio_mode, rate_lambda=self.config.rate_lambda,
                progress=self._train_progress,
                rd_warmup_frac=self.config.rd_warmup_frac,
                rd_ramp_frac=self.config.rd_ramp_frac,
            )
            pure_rd = (
                self.config.ratio_mode in ("lagrangian", "rd_ramp")
                or (self.config.ratio_mode == "rd_after_warmup" and self._train_progress >= self.config.rd_warmup_frac)
            )
            aux = aux + (comp if pure_rd else self.config.ratio_weight * comp)

        # Unpenalized continuous rotary pool forget gate (if decoupled from trigger)
        pool_p = torch.sigmoid(stage.pool_gate(h).float().squeeze(-1)) if stage.pool_gate is not None else p

        # Optional calibrated VoI regressor:
        # - voi_real_dt=True: exact 2-pass causal fixed-point using real trunk fires (0.08 ms)
        # - voi_real_dt=False (legacy v5): uses dt from pool_gate
        v_pred: Tensor | None = None
        if s == 0 and stage.voi_head is not None:
            if self.config.voi_real_dt:
                with torch.no_grad():
                    v0 = stage.voi_head(h, doc_starts, None)
                    marks0 = (v0 > self.config.voi_lambda) if voi_use_head else (p.detach() > 0.5)
                    prev_marks = torch.zeros_like(doc_starts)
                    if L > 1:
                        prev_marks[:, 1:] = marks0[:, :-1]
                    dt_seg = compute_causal_dt(prev_marks, doc_starts)
                v_pred = stage.voi_head(h, doc_starts, dt_seg)
            elif stage.pool_gate is not None:
                prev_marks = torch.zeros_like(doc_starts)
                if L > 1:
                    prev_marks[:, 1:] = pool_p[:, :-1].detach() > 0.5
                dt_seg = compute_causal_dt(prev_marks, doc_starts)
                v_pred = stage.voi_head(h, doc_starts, dt_seg)
            else:
                v_pred = stage.voi_head(h, doc_starts, None)

        # Diagnostic override (random boundary counterfactual)
        if boundaries is not None and s == 0:
            p = boundaries(p)
            logits = torch.logit(p.clamp(1e-4, 1.0 - 1e-4))
            natural = p > 0.5
        elif voi_use_head and v_pred is not None:
            natural = v_pred.detach() > self.config.voi_lambda
        elif self.training and self._gumbel_tau_cur > 0 and boundaries is None:
            u = torch.rand_like(logits).clamp(1e-5, 1.0 - 1e-5)
            logistic = torch.log(u) - torch.log1p(-u)
            natural = (logits + self._gumbel_tau_cur * logistic) > 0.0
        else:
            natural = p > 0.5
        if s > 0:
            natural = natural & valid

        # Causal per-row / packed guard
        if s == 0:
            limit = self.stage_slots(0, row_length)
            ends = natural & (natural.long().cumsum(1) <= limit)
            max_total = orig_batch * limit
        else:
            max_total = orig_batch * self.stage_slots(s, row_length)
            ends = natural & (natural.long().cumsum(1) <= max_total)

        # 4. Causal HiT Soft-Chunk Rotary Pooling (differentiable in EVERY pool_p_t!)
        pooled = stage.pool(h, pool_p, doc_starts)

        # 5. Pack selected chunks into flat (1, M_cap, D) with exact cu_seqlens
        layout = pack_chunks(ends, doc_starts, max_total)
        flat_pooled = pooled.flatten(0, 1)
        selected = flat_pooled[layout.end_pos].unsqueeze(0)
        selected = selected * layout.valid_slot[None, :, None].type_as(selected)
        lifted = self.part(("lift", s), layout.capacity, stage.lift)(selected)

        # Optional chunk-anchored lexical word memory (into trunk) & prefix/prev ids (for readout)
        prefix_ids: Tensor | None = None
        prev_ids: Tensor | None = None
        chunk_hashes: Tensor | None = None
        need_strings = s == 0 and (
            self.chunk_memory is not None
            or self.chunk_trie is not None
            or (self.training and self.chunk_infonce_q is not None)
        )
        if need_strings:
            with torch.no_grad():
                seg_ends = ends | (inputs == BYTE_EOT)
                strings = block_prefix_hash(inputs, seg_ends, self.powers_for(L, inputs.device))
                chunk_hashes = strings.flatten()[layout.end_pos]
            if self.chunk_memory is not None:
                chunk_ids = self.chunk_memory.ids_from_strings(chunk_hashes, layout.valid_slot)
                lifted = self.part(("chunk_memory",), layout.capacity, self.chunk_memory)(lifted, chunk_ids)
            if self.chunk_trie is not None:
                prefix_ids = torch.where(seg_ends, strings.new_zeros(()), hash_bucket(strings, self.chunk_trie.bits))
                if self.chunk_trie.prev_out is not None:
                    prev_ids = torch.where(
                        seg_ends & (inputs != BYTE_EOT),
                        hash_bucket(strings, self.chunk_trie.prev_bits),
                        strings.new_zeros(()),
                    )

        # 6. Inner stage or Main trunk on packed (1, M_cap, D_inner)
        if s + 1 < len(self.stages):
            z_inner, inner_aux, _ = self._run_stage(
                s + 1,
                lifted,
                layout.valid_slot.unsqueeze(0),
                layout.is_seg_start.unsqueeze(0),
                inputs,
                row_length,
                orig_batch,
                ablate_global,
                boundaries,
                cu_seqlens=layout.cu_seqlens,
                cu_seqlens_cpu=layout.cu_seqlens_cpu,
                pos_in_doc=layout.pos_in_doc,
                doc_id_packed=layout.chunk_doc_id,
                cu_seqlens_i32=layout.cu_seqlens_i32,
            )
            aux = aux + inner_aux
        else:
            use_fa4 = self.main.use_fa4 and lifted.is_cuda
            main_local = (
                build_doc_block_mask(layout.chunk_doc_id, window=self.main.window)
                if (self.main.windowed and not use_fa4)
                else None
            )
            main_global = (
                build_doc_block_mask(layout.chunk_doc_id)
                if (self.main.has_global and not use_fa4)
                else None
            )
            main_args = (
                lifted,
                main_local,
                main_global,
                layout.cu_seqlens,
                layout.cu_seqlens_cpu,
                layout.pos_in_doc,
                layout.cu_seqlens_i32,
            )
            if self.pkm is not None and self.config.pkm_placement in ("mid", "both") and s == 0 and not ablate_global:
                mid = len(self.main.blocks) // 2
                end = len(self.main.blocks)
                lo_fn = (
                    self.compiled[("main_lo",)]
                    if self._compile
                    else (lambda *a: self.main.forward_range(*a, start=0, end=mid, apply_final_norm=False))
                )
                hi_fn = (
                    self.compiled[("main_hi",)]
                    if self._compile
                    else (lambda *a: self.main.forward_range(*a, start=mid, end=end, apply_final_norm=True))
                )
                if self._compile:
                    self._graphs.add(("main_lo", layout.capacity, torch.is_grad_enabled()))
                    self._graphs.add(("main_hi", layout.capacity, torch.is_grad_enabled()))
                z_mid = lo_fn(*main_args)
                mid_mod = self.mid_pkm if self.mid_pkm is not None else self.pkm
                mid_key = ("mid_pkm",) if self.mid_pkm is not None else ("pkm",)
                z_mid = self.part(mid_key, layout.capacity, mid_mod)(z_mid, layout.valid_slot)
                z_inner = hi_fn(z_mid, *main_args[1:])
                if self.mid_pkm is not None:
                    z_inner = self.part(("pkm",), layout.capacity, self.pkm)(z_inner, layout.valid_slot)
            else:
                z_inner = self.part(("main",), layout.capacity, self.main)(*main_args)
                if self.pkm is not None and s == 0 and not ablate_global:
                    z_inner = self.part(("pkm",), layout.capacity, self.pkm)(z_inner, layout.valid_slot)
            if self.training and self.mtp_heads is not None and self.config.mtp_weight > 0 and s == 0 and not ablate_global:
                aux = aux + self.config.mtp_weight * self._next_chunk_mtp_loss(z_inner, layout, inputs, valid)
            if self.training and self.nextlat_dyn is not None and self.config.nextlat_weight > 0 and s == 0 and not ablate_global:
                aux = aux + self._chunk_nextlat_loss(z_inner, lifted, layout, inputs, valid, p_flat=p.flatten())
            if self.training and self.chunk_infonce_q is not None and self.config.chunk_infonce_weight > 0 and s == 0 and not ablate_global and chunk_hashes is not None:
                aux = aux + self.config.chunk_infonce_weight * self._chunk_infonce_loss(z_inner, lifted, layout, chunk_hashes)

        if ablate_global and s == 0:
            z_inner = torch.zeros_like(z_inner)

        # 7. Segment-reset Dechunk EMA + Unpack back to (B, L, D_inner)
        ema_p = torch.sigmoid(stage.ema_gate(h).float().squeeze(-1)) if stage.ema_gate is not None else p
        p_flat = ema_p.flatten()
        weight = torch.where(layout.valid_slot, p_flat[layout.end_pos], p_flat.new_ones(layout.capacity)).unsqueeze(0)
        z_ema = packed_ema_chunks(z_inner, weight, layout.is_seg_start, stage.start)
        table = torch.cat([stage.start.type_as(z_ema).view(1, 1, -1), z_ema], dim=1).squeeze(0)
        routed = table[layout.route_flat].view(B, L, -1)
        routed = stage.route_norm(routed)

        # Optional confidence scaling (default: "none", since rotary pool + EMA are unbiased)
        if self.config.confidence != "none":
            c = torch.where(ends, p, 1.0 - p)
            if self.config.confidence == "ste":
                routed = routed + (c - c.detach()).unsqueeze(-1).type_as(routed) * routed
            elif self.config.confidence == "direct":
                routed = routed * c.unsqueeze(-1).type_as(routed)

        # 8. FiLM Decoder with projected encoder skip (HiT skip fusion)
        dec_in = h + stage.skip_proj(h)
        if s == 0:
            dec_local = self.window_mask_for(stage.decoder, L, x.device)
            dec_global = None
        else:
            dec_local = build_doc_block_mask(doc_id_packed, window=stage.decoder.window) if stage.decoder.windowed else None
            dec_global = build_doc_block_mask(doc_id_packed) if stage.decoder.has_global else None
        out = self.part(("decoder", s), L, stage.decoder)(
            dec_in, routed, dec_local, dec_global, cu_seqlens, cu_seqlens_cpu, pos_in_doc
        )

        p_trace = torch.sigmoid((v_pred.detach() - self.config.voi_lambda) * 2.0) if (voi_use_head and v_pred is not None) else p.detach()
        self.last_trace.insert(
            0,
            StageTrace(
                p=p_trace,
                ends=ends,
                natural=natural,
                valid=valid,
                capacity=layout.capacity,
                total_chunks=layout.total_chunks,
                length=L,
                doc_starts=doc_starts,
            ),
        )
        voi_ctx = (h, doc_starts, ends, pool_p, ema_p, v_pred) if (s == 0 and v_pred is not None and self.training and not ablate_global) else None
        return out, aux, ((routed, prefix_ids, prev_ids, voi_ctx) if s == 0 else None)

    def forward(
        self,
        inputs: Tensor,
        targets: Tensor,
        ablate_global: bool = False,
        boundaries=None,
    ) -> tuple[Tensor, Tensor]:
        self.last_trace = []
        B, T = inputs.shape
        valid = targets >= 0
        doc_starts = torch.zeros_like(inputs, dtype=torch.bool)
        doc_starts[:, 0] = True
        if T > 1:
            # Reset only at real document starts, not between consecutive EOT padding bytes.
            doc_starts[:, 1:] = (inputs[:, :-1] == BYTE_EOT) & (inputs[:, 1:] != BYTE_EOT)

        raw_hashes = None
        if self._max_ngram_order > 0:
            with torch.no_grad():
                raw_hashes = raw_ngram_hashes(inputs, self._max_ngram_order)
        x = self.part(("embed",), T, self.embed)(inputs, raw_hashes)
        out, aux, readout_ctx = self._run_stage(
            0, x, valid, doc_starts, inputs, T, B, ablate_global, boundaries
        )
        routed_inner, prefix_ids, prev_ids, voi_ctx = readout_ctx
        nll = self.part(("readout",), T, self.readout)(out, targets, routed_inner, inputs, prefix_ids, raw_hashes, prev_ids)
        if voi_ctx is not None:
            self._voi_call_idx += 1
            if (self._voi_call_idx % self.config.voi_probe_every) == 0:
                aux = aux + self._voi_regress_loss(inputs, targets, valid, raw_hashes, nll, voi_ctx)
        self.last_stats = self.stats(aux) if self.collect_stats else {}
        return nll, aux * valid.float()

    def byte_stage_probability(self, inputs: Tensor) -> Tensor:
        B, T = inputs.shape
        doc_starts = torch.zeros_like(inputs, dtype=torch.bool)
        doc_starts[:, 0] = True
        if T > 1:
            # Reset only at real document starts, not between consecutive EOT padding bytes.
            doc_starts[:, 1:] = (inputs[:, :-1] == BYTE_EOT) & (inputs[:, 1:] != BYTE_EOT)
        raw_hashes = None
        if self._max_ngram_order > 0:
            with torch.no_grad():
                raw_hashes = raw_ngram_hashes(inputs, self._max_ngram_order)
        x = self.part(("embed",), T, self.embed)(inputs, raw_hashes)
        stage = self.stages[0]
        h = self.part(("encoder", 0), T, stage.encoder)(x, self.window_mask_for(stage.encoder, T, x.device))
        return torch.sigmoid(self.part(("router", 0), T, stage.router)(h, doc_starts))

    # -- Batched stateful stepping (post-training / RL readiness contract) --

    @torch.no_grad()
    def step_batch(self, inputs: Tensor) -> Tensor:
        """Exact batched autoregressive logits via causal prefix stepping.

        Demonstrates the batched dynamic-chunk stepping contract where only
        rows firing a boundary on byte ``t`` advance the inner trunk state,
        keeping exact parity with full ``forward``. (Dedicated incremental KDA
        and KV-cache state kernels plug directly into this interface in Gate 4.)
        """
        B, T = inputs.shape
        if self.config.stages[0].encoder != "a1" or self.config.stages[0].decoder != "a1":
            # Full forward parity path for arbitrary stacks
            dummy_targets = torch.zeros_like(inputs)
            doc_starts = torch.zeros_like(inputs, dtype=torch.bool)
            doc_starts[:, 0] = True
            if T > 1:
                doc_starts[:, 1:] = (inputs[:, :-1] == BYTE_EOT) & (inputs[:, 1:] != BYTE_EOT)
            x = self.embed(inputs)
            out, _, readout_ctx = self._run_stage(0, x, torch.ones_like(inputs, dtype=torch.bool), doc_starts, inputs, T, B, False, None)
            routed_inner, prefix_ids, prev_ids, _ = readout_ctx
            dec_pkm_logits: Tensor | None = None
            if self.dec_pkm is not None:
                if self.dec_pkm.logit_out > 0:
                    dec_pkm_logits = self.dec_pkm(out)
                else:
                    out = self.dec_pkm(out)
            logits = self.head(out)
            if dec_pkm_logits is not None:
                logits = logits.float() + dec_pkm_logits
            if self.trie_readout is not None and routed_inner is not None:
                logits = logits + self.trie_readout(routed_inner, inputs)
            if self.chunk_trie is not None and routed_inner is not None and prefix_ids is not None:
                logits = logits + self.chunk_trie(routed_inner, prefix_ids, prev_ids)
            return softcap(logits.float())
        # Explicit byte-by-byte streaming state for attention-only contract verification
        stage = self.stages[0]
        d0 = stage.config.dim
        dm = self.config.main.dim
        C = d0 // 2
        sr = torch.zeros(B, C, device=inputs.device, dtype=torch.float32)
        si = torch.zeros(B, C, device=inputs.device, dtype=torch.float32)
        z_den = torch.zeros(B, device=inputs.device, dtype=torch.float32)
        h_prev = torch.zeros(B, d0, device=inputs.device, dtype=torch.float32)
        p_prev = torch.ones(B, device=inputs.device, dtype=torch.float32)
        z_bar = stage.start.float().unsqueeze(0).expand(B, -1).clone()
        # Per-row chunk history for main trunk (active-subset stepping!)
        chunk_hist: list[list[Tensor]] = [[] for _ in range(B)]
        x_all = self.embed(inputs)
        enc_mask = build_window_mask(T, stage.encoder.window, inputs.device)
        h_all = stage.encoder(x_all, enc_mask)
        routed_steps = []
        cf = stage.pool.cos_f.float()[None, :]
        sf = stage.pool.sin_f.float()[None, :]
        for t in range(T):
            doc_start_t = (
                torch.ones(B, dtype=torch.bool, device=inputs.device)
                if t == 0
                else ((inputs[:, t - 1] == BYTE_EOT) & (inputs[:, t] != BYTE_EOT))
            )
            ht = h_all[:, t]
            hp = torch.where(doc_start_t[:, None], h_prev.new_zeros(()), h_prev)
            feat = torch.cat([ht.float(), ht.float() - hp], dim=-1)
            raw = stage.router.out(stage.router.hidden(feat.type_as(ht)).relu().square()).float().squeeze(-1)
            logits_r = stage.router.logit_cap * torch.tanh(raw / stage.router.logit_cap)
            pt = torch.sigmoid(logits_r)
            gt = torch.where(doc_start_t, p_prev.new_zeros(()), 1.0 - p_prev)
            wt = F.softplus(stage.pool.salience(ht).float().squeeze(-1)) + 0.1
            vt = stage.pool.v_proj(ht).float().view(B, C, 2)
            nsr = gt[:, None] * (cf * sr - sf * si) + wt[:, None] * vt[..., 0]
            nsi = gt[:, None] * (sf * sr + cf * si) + wt[:, None] * vt[..., 1]
            z_den = gt * z_den + wt
            sr, si = nsr, nsi
            pooled = torch.stack((sr / (z_den[:, None] + 1e-6), si / (z_den[:, None] + 1e-6)), dim=-1).reshape(B, d0)
            pooled_h = stage.pool.pool_norm(pooled.type_as(ht)) + stage.pool.end_proj(ht)
            # Reset z_bar on document start
            z_bar = torch.where(doc_start_t[:, None], stage.start.float()[None, :], z_bar)
            for b_idx in range(B):
                if doc_start_t[b_idx]:
                    chunk_hist[b_idx] = []
            # Active-subset main trunk stepping!
            fired = pt > 0.5
            active = fired.nonzero(as_tuple=False).squeeze(-1).tolist()
            for b_idx in active:
                lifted_b = stage.lift(pooled_h[b_idx : b_idx + 1].unsqueeze(0))  # (1, 1, dm)
                chunk_hist[b_idx].append(lifted_b)
                seq_b = torch.cat(chunk_hist[b_idx], dim=1)  # (1, k, dm)
                if self.pkm is not None and self.config.pkm_placement in ("mid", "both"):
                    mid = len(self.main.blocks) // 2
                    end = len(self.main.blocks)
                    z_seq = self.main.forward_range(seq_b, start=0, end=mid, apply_final_norm=False)
                    z_seq = (self.mid_pkm if self.mid_pkm is not None else self.pkm)(z_seq)
                    z_seq = self.main.forward_range(z_seq, start=mid, end=end, apply_final_norm=True)
                    if self.mid_pkm is not None:
                        z_seq = self.pkm(z_seq)
                else:
                    z_seq = self.main(seq_b)
                    if self.pkm is not None:
                        z_seq = self.pkm(z_seq)
                z_b = z_seq[0, -1].float()
                pb = torch.sigmoid(stage.ema_gate(ht[b_idx : b_idx + 1]).float()).squeeze() if stage.ema_gate is not None else pt[b_idx]
                z_bar[b_idx] = pb * z_b + (1.0 - pb) * z_bar[b_idx]
            routed_steps.append(stage.route_norm(z_bar.type_as(ht)))
            h_prev = ht.float()
            p_prev = pt
        routed = torch.stack(routed_steps, dim=1)
        dec_mask = build_window_mask(T, stage.decoder.window, inputs.device)
        out = stage.decoder(h_all + stage.skip_proj(h_all), routed, dec_mask)
        dec_pkm_logits: Tensor | None = None
        if self.dec_pkm is not None:
            if self.dec_pkm.logit_out > 0:
                dec_pkm_logits = self.dec_pkm(out)
            else:
                out = self.dec_pkm(out)
        logits = self.head(out)
        if dec_pkm_logits is not None:
            logits = logits.float() + dec_pkm_logits
        if self.trie_readout is not None:
            logits = logits + self.trie_readout(routed, inputs)
        return softcap(logits.float())

    # -- telemetry & FLOP accounting ----------------------------------------

    @torch.no_grad()
    def stats(self, aux: Tensor) -> dict[str, Tensor]:
        stats: dict[str, Tensor] = {"aux_loss": aux.detach()}
        executed = 1.0
        flops = 0.0
        B = self.last_trace[0].p.size(0)
        L0 = self.last_trace[0].length
        valid0 = self.last_trace[0].valid.sum().clamp(min=1)
        for s, trace in enumerate(self.last_trace):
            p = trace.p
            n = trace.valid.sum().clamp(min=1)
            hard = (p > 0.5) & trace.valid
            rest = ~hard & trace.valid
            avg_len = trace.length if s == 0 else trace.capacity / max(B, 1)
            flops += executed * (self.flop_costs[f"stage{s}"] + self.slot_flop_costs[f"stage{s}"] * avg_len)
            executed = trace.capacity / (B * L0)
            stats |= {
                f"s{s}_chunks_per_byte": (trace.ends & trace.valid).sum() / valid0,
                f"s{s}_router_rate": hard.sum() / n,
                f"s{s}_mean_p": torch.where(trace.valid, p, 0.0).sum() / n,
                f"s{s}_mean_p_end": torch.where(hard, p, 0.0).sum() / hard.sum().clamp(min=1),
                f"s{s}_mean_p_rest": torch.where(rest, p, 0.0).sum() / rest.sum().clamp(min=1),
                f"s{s}_dropped_end_fraction": (trace.natural & ~trace.ends).sum() / trace.natural.sum().clamp(min=1),
                f"s{s}_capacity": p.new_tensor(float(trace.capacity)),
                f"s{s}_pack_util": p.new_tensor(float(trace.total_chunks) / max(trace.capacity, 1)),
            }
        avg_main_len = self.last_trace[-1].capacity / max(B, 1)
        main = self.flop_costs["main"] + self.slot_flop_costs["main"] * avg_main_len
        stats["flops_per_byte"] = self.last_trace[0].p.new_tensor(float(flops + executed * main))
        if self.config.voi_weight > 0 and self.config.voi_mode in ("none", "nextlat"):
            stats["voi_tau"] = self.voi_tau.detach().float()
        if self.config.voi_mode == "regress" and self._last_voi_stats:
            stats |= self._last_voi_stats
        if self.mid_pkm is not None:
            stats["mid_pkm_gain_rms"] = self.mid_pkm.gain.detach().float().square().mean().sqrt()
        if self.pkm is not None:
            stats["pkm_gain_rms"] = self.pkm.gain.detach().float().square().mean().sqrt()
        if self.dec_pkm is not None:
            stats["dec_pkm_gain_rms"] = self.dec_pkm.gain.detach().float().square().mean().sqrt()
        if self._last_infonce_loss is not None:
            stats["infonce_loss"] = self._last_infonce_loss
        return stats

    @cached_property
    def flop_costs(self) -> dict[str, float]:
        def stack_cost(stack: Stack) -> float:
            windowed = sum(
                12 * b.attn.head_dim * b.attn.num_heads * stack.window
                for b in stack.blocks
                if isinstance(b.attn, LocalAttention)
            )
            return 6 * sum(p.numel() for p in stack.parameters() if p.ndim == 2) + windowed

        costs = {}
        for s, stage in enumerate(self.stages):
            own = sum(
                p.numel()
                for m in (stage.router, stage.pool_gate, stage.ema_gate, stage.voi_head, stage.pool, stage.skip_proj, stage.entropy_head)
                if m is not None
                for p in m.parameters()
                if p.ndim == 2
            )
            costs[f"stage{s}"] = stack_cost(stage.encoder) + stack_cost(stage.decoder) + 6 * own
        costs["stage0"] += 6 * self.head.weight.numel()
        if self.embed.ngram_proj is not None:
            costs["stage0"] += 6 * self.embed.ngram_proj.weight.numel()
        if self.trie_readout is not None:
            costs["stage0"] += 6 * self.trie_readout.head.weight.numel()
            if self.trie_readout.prefix_proj is not None:
                costs["stage0"] += 6 * self.trie_readout.prefix_proj.weight.numel()
        if self.chunk_trie is not None:
            costs["stage0"] += 6 * self.chunk_trie.head.weight.numel()
            if self.chunk_trie.prefix_proj is not None:
                costs["stage0"] += 6 * self.chunk_trie.prefix_proj.weight.numel()
            if self.chunk_trie.prev_proj is not None:
                costs["stage0"] += 6 * self.chunk_trie.prev_proj.weight.numel()
        costs["main"] = stack_cost(self.main)
        if self.chunk_memory is not None and self.chunk_memory.proj is not None:
            costs["main"] += 6 * self.chunk_memory.proj.weight.numel()
        if self.mid_pkm is not None:
            mpkm_lin = self.mid_pkm.q_proj.weight.numel() + self.mid_pkm.val_proj.weight.numel()
            mpkm_keys = 12 * self.mid_pkm.n_heads * self.mid_pkm.n_sub * self.mid_pkm.key_dim
            costs["main"] += 6 * mpkm_lin + mpkm_keys
        if self.pkm is not None:
            pkm_lin = self.pkm.q_proj.weight.numel() + self.pkm.val_proj.weight.numel()
            pkm_keys = 12 * self.pkm.n_heads * self.pkm.n_sub * self.pkm.key_dim
            costs["main"] += 6 * pkm_lin + pkm_keys
        if self.dec_pkm is not None:
            dpkm_lin = self.dec_pkm.q_proj.weight.numel() + self.dec_pkm.val_proj.weight.numel()
            dpkm_keys = 12 * self.dec_pkm.n_heads * self.dec_pkm.n_sub * self.dec_pkm.key_dim
            costs["stage0"] += 6 * dpkm_lin + dpkm_keys
        keys = [f"stage{s}" for s in range(1, len(self.stages))] + ["main"]
        for key, stage in zip(keys, self.stages):
            costs[key] += 6 * stage.lift.proj.weight.numel()
        return costs

    @cached_property
    def slot_flop_costs(self) -> dict[str, float]:
        def stack_cost(stack: Stack) -> float:
            return sum(
                6 * b.attn.head_dim * b.attn.num_heads
                for b in stack.blocks
                if isinstance(b.attn, CausalSelfAttention)
            )

        costs = {f"stage{s}": stack_cost(stage.encoder) + stack_cost(stage.decoder) for s, stage in enumerate(self.stages)}
        costs["main"] = stack_cost(self.main)
        return costs


    def optimizer_overrides(self) -> tuple[list[dict], list[tuple[nn.Parameter, int]]]:
        """Per-parameter optimizer overrides for ``pkm_opt_mode='v8'``:
        - PKM value tables get AdamW ``lr=0.20, weight_decay=0.0`` (stops high-LR
          co-adaptation thrashing and idle-slot decay across 65k-131k slots).
        - PKM keys get per-head Muon (``heads=n_heads``) with ``weight_decay=0.0``
          (halves step size and stops angular velocity drift on cosine-normalized keys).
        """
        if self.config.pkm_opt_mode != "v8":
            return [], []
        pkm_vals: list[nn.Parameter] = []
        pkm_keys: list[tuple[nn.Parameter, int]] = []
        for mod in (self.mid_pkm, self.pkm, self.dec_pkm):
            if mod is not None:
                pkm_vals.append(mod.values.weight)
                pkm_keys.append((mod.keys_0, mod.n_heads))
                pkm_keys.append((mod.keys_1, mod.n_heads))
        adam_specs = [dict(params=pkm_vals, lr=0.20, weight_decay=0.0)] if pkm_vals else []
        return adam_specs, pkm_keys


def build_model(config: HNet3Config) -> HNet3:
    return HNet3(config)


@torch.no_grad()
def initialize(model: HNet3, seed: int) -> None:
    torch.manual_seed(seed)
    poison_parameters(model)
    initialize_blocks(model)
    model.embed.byte_embed.weight.normal_()
    if model.embed.ngram_embed is not None:
        model.embed.ngram_embed.weight.normal_()
        model.embed.ngram_gain.zero_()
    if model.embed.ngram_proj is not None:
        normal_init(model.embed.ngram_proj.weight)
    zero_init(model.head)
    if model.mtp_heads is not None:
        zero_init(model.mtp_heads)
    if model.nextlat_dyn is not None:
        model.nextlat_dyn.norm_x.weight.fill_(1.0)
        for m in model.nextlat_dyn.mlp.modules():
            if isinstance(m, nn.Linear):
                m.weight.normal_(mean=0.0, std=0.02)
    if model.nextlat_head is not None:
        zero_init(model.nextlat_head)
    if model.mid_pkm is not None:
        model.mid_pkm.reset_parameters(normal_init)
    if model.pkm is not None:
        model.pkm.reset_parameters(normal_init)
    if model.dec_pkm is not None:
        model.dec_pkm.reset_parameters(normal_init)
    if model.chunk_infonce_q is not None and model.chunk_infonce_k is not None:
        normal_init(model.chunk_infonce_q.weight)
        normal_init(model.chunk_infonce_k.weight)
    model.voi_tau.zero_()
    model.voi_active_flag.zero_()
    if model.trie_readout is not None:
        model.trie_readout.prefix_embed.weight.normal_()
        if model.trie_readout.prefix_proj is not None:
            normal_init(model.trie_readout.prefix_proj.weight)
        model.trie_readout.prefix_gain.fill_(0.1)
        zero_init(model.trie_readout.head)
    if model.chunk_memory is not None:
        model.chunk_memory.embed.weight.normal_()
        if model.chunk_memory.proj is not None:
            normal_init(model.chunk_memory.proj.weight)
        model.chunk_memory.gain.zero_()
    if model.chunk_trie is not None:
        model.chunk_trie.prefix_out.weight.normal_()
        if model.chunk_trie.prefix_proj is not None:
            normal_init(model.chunk_trie.prefix_proj.weight)
        if model.chunk_trie.prev_out is not None:
            model.chunk_trie.prev_out.weight.normal_()
            model.chunk_trie.prev_out.weight[0].zero_()
        if model.chunk_trie.prev_proj is not None:
            normal_init(model.chunk_trie.prev_proj.weight)
        model.chunk_trie.prefix_gain.fill_(0.1)
        zero_init(model.chunk_trie.head)
    for stage in model.stages:
        stage.router.reset()
        if stage.pool_gate is not None:
            zero_init(stage.pool_gate)
            stage.pool_gate.bias.fill_(-math.log(max(stage.config.target - 1.0, 1e-3)))
        if stage.ema_gate is not None:
            zero_init(stage.ema_gate)
            stage.ema_gate.bias.fill_(2.0)  # sigmoid(2.0)=0.88 smooth start near p_given_end
        if stage.voi_head is not None:
            stage.voi_head.reset(init_bias=max(model.config.voi_lambda + 0.1, 0.5))
        if stage.entropy_head is not None:
            normal_init(stage.entropy_head.hidden.weight)
            stage.entropy_head.hidden.bias.zero_()
            normal_init(stage.entropy_head.out.weight)
            stage.entropy_head.out.bias.zero_()
        normal_init(stage.pool.v_proj.weight)
        normal_init(stage.pool.salience.weight)
        stage.pool.salience.bias.zero_()
        normal_init(stage.pool.end_proj.weight)
        normal_init(stage.lift.proj.weight)
        stage.start.zero_()
        zero_init(stage.skip_proj)
        # First decoder block shift is live; later shifts and all FiLM scales start at 0
        normal_init(stage.decoder.beta[0].weight)
        for beta in stage.decoder.beta[1:]:
            zero_init(beta)
        if stage.decoder.gamma is not None:
            for gamma in stage.decoder.gamma:
                zero_init(gamma)
    require_initialized(model)


def lookup_tables(model: HNet3) -> list[nn.Parameter]:
    tables = [model.embed.byte_embed.weight]
    if model.embed.ngram_embed is not None:
        tables.append(model.embed.ngram_embed.weight)
    if model.trie_readout is not None:
        tables.append(model.trie_readout.prefix_embed.weight)
    if model.chunk_memory is not None:
        tables.append(model.chunk_memory.embed.weight)
    if model.chunk_trie is not None:
        tables.append(model.chunk_trie.prefix_out.weight)
        if model.chunk_trie.prev_out is not None:
            tables.append(model.chunk_trie.prev_out.weight)
    if model.mid_pkm is not None:
        tables.append(model.mid_pkm.values.weight)
    if model.pkm is not None:
        tables.append(model.pkm.values.weight)
    if model.dec_pkm is not None:
        tables.append(model.dec_pkm.values.weight)
    return tables


def direct_outputs(model: HNet3) -> list[nn.Parameter]:
    outputs = [model.head.weight]
    if model.dec_pkm is not None and model.dec_pkm.logit_out > 0:
        outputs.append(model.dec_pkm.val_proj.weight)
    if model.mtp_heads is not None:
        outputs.append(model.mtp_heads.weight)
    if model.nextlat_head is not None:
        outputs.append(model.nextlat_head.weight)
    if model.trie_readout is not None:
        outputs.append(model.trie_readout.head.weight)
    if model.chunk_trie is not None:
        outputs.append(model.chunk_trie.head.weight)
    for stage in model.stages:
        outputs += [p for p in stage.router.parameters() if p.ndim == 2]
        if stage.pool_gate is not None:
            outputs.append(stage.pool_gate.weight)
        if stage.ema_gate is not None:
            outputs.append(stage.ema_gate.weight)
        if stage.voi_head is not None:
            outputs += [p for p in stage.voi_head.parameters() if p.ndim == 2]
        outputs.append(stage.pool.salience.weight)
        if stage.entropy_head is not None:
            outputs += [p for p in stage.entropy_head.parameters() if p.ndim == 2]
    return outputs


def parameter_report(model: HNet3) -> dict[str, int]:
    tables = {id(p) for p in lookup_tables(model)}
    total = sum(p.numel() for p in model.parameters())
    lookup = sum(p.numel() for p in model.parameters() if id(p) in tables)
    report = {
        "total": total,
        "lookup": lookup,
        "compute": total - lookup,
        "main": sum(p.numel() for p in model.main.parameters()),
    }
    for s, stage in enumerate(model.stages):
        report[f"stage{s}"] = sum(p.numel() for p in stage.parameters())
    return report


def flops_per_byte(model: HNet3) -> dict[str, float]:
    report: dict[str, float] = {}
    rate = 1.0
    length = float(model.config.seq_len)
    for s, stage in enumerate(model.stages):
        report[f"stage{s}"] = rate * (model.flop_costs[f"stage{s}"] + model.slot_flop_costs[f"stage{s}"] * length)
        rate /= stage.config.target
        length /= stage.config.target
    report["main"] = rate * (model.flop_costs["main"] + model.slot_flop_costs["main"] * length)
    return report
