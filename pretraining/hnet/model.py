"""H-Net: dynamic chunking from bytes, on the measured KDA8 main network.

Hwang, Wang and Gu 2025 (v1, arXiv 2507.07955) and what Cartesia's 2026 "From
Tokens to Bytes" posts disclose about its successor (v2). No v2 code or
equations are public; `docs/hnet_notes_20261104.md` separates what is stated
from what is inferred, and each inference here is a named `HNetConfig` choice
rather than a fixed decision (`pretraining/hnet/variants.py` tabulates them).

For stage ``s`` (paper eqs 1-3, upstream's forward order):

    h = E(x)                      encoder, ends in RMSNorm
    r = Linear(h)                 zero-init residual weight
    p = router(h)                 end probability per position
    b = p > 0.5                   deterministic, in training and in generation
    x' = select(h, b)             pure selection of the firing positions
    z' = next stage or M(x')      KDA8 ("k3T1k3T1") at the innermost stage
    z = dechunk(z', p, b)         EMA over chunks, then plug back
    out = D(z * confidence + r)   decoder, ends in RMSNorm

Where this differs from upstream, and why:

* KDA replaces Mamba-2. It is this repository's measured linear-time mixer and
  it uses the same chunk-kernel machinery; `mamba_ssm` is not a dependency.
* Dechunk computes ``zbar_k = P_k z_k + (1 - P_k) zbar_{k-1}`` by pointer
  jumping instead of upstream's Mamba kernel with ``dt = -log(1 - p)``, which
  divides by ``dt`` in bf16 and must clamp p. Selected p exceeds 1/2, so after m
  doublings the truncated tail is below ``2 ** -(2 ** m)``: six are exact in
  float32 at any length, and the shape is static.
* Chunk slots are right padding in *causal* mixers, so a padded slot cannot
  affect a real chunk and no attention mask is needed. Stage lengths come from
  a geometric grid of capacities (`capacity_grid`), so a dynamic chunk count
  means a bounded set of static graphs rather than dynamic-shape compilation.
  Capacity depends on the microbatch but cannot leak: unlike a shared budget,
  it never changes a decision, only how much padding follows it. The only
  decision-changing limit is the per-row causal `max_chunk_fraction` guard, a
  memory bound on the early-training spike with `dropped_end_fraction` logged.
* Unary and self routers start *firing* at the target rate (see their `reset`).
  Upstream's cosine router starts near half, which the ratio loss then brings
  down; a bias on mean p alone would start these with no chunks at all.
* ``coupling="project"`` and ``memory_bits`` are not upstream's. They connect the
  stages the way `pretraining.hbyte` does: the inner network's whole state enters
  before every decoder block, and strings hash into lookup memories.
* Following this repository's byte models rather than upstream: bf16 residual
  streams, a zero-init head, this repository's linear init, and no forced
  boundary or EMA reset at a document start inside a row.

Causality: the decoder state at position ``t`` scores byte ``t + 1``. It reads
chunk ``k`` only if chunk ``k`` was selected at or before ``t``, and selection
reads ``h`` at or before ``t``. A firing byte's own chunk is available at that
byte under the ``same`` alignment; that is causal because the label is the next
byte.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask

from pretraining.engine.layers import (
    BYTE_EOT,
    BYTE_VOCAB,
    CausalSelfAttention,
    KimiDeltaAttention,
    Linear,
    LocalAttention,
    ReluSquaredMLP,
    RMSNorm,
    block_prefix_hash,
    hash_bucket,
    hashed_ngram_ids,
    initialize_blocks,
    normal_init,
    poison_parameters,
    prefix_powers,
    require_initialized,
    sliding_window_mask,
    softcap,
    zero_init,
)

ROUTERS = ("pair", "unary", "self", "stride", "word", "bpe", "entropy", "surprise", "model_surprise")
# Fixed rules, to measure what placement is worth; no loss reaches them.
RULE_ROUTERS = ("stride", "word", "bpe")
FIRST = ("forced", "start")
MEMORY_KEYS = ("hash", "learned")
ALIGNMENTS = ("same", "delayed", "previous")
POOLS = ("end", "mean", "attn")
RATE_CONTROLS = ("loss", "threshold")
DECHUNKS = ("ema", "repeat")
CONFIDENCES = ("ste", "direct", "none")
RATIO_FORMS = ("eq10", "two_sided", "ceiling")
RATIO_SCOPES = ("batch", "row")
LR_MODES = ("uniform", "eq11", "batch_only")
COUPLINGS = ("pad", "project")

# Bytes per GPT-2 token on the paper's corpus (N_GPT, eq 11).
N_GPT = 4.6
# Pointer-jumping doublings that make the EMA exact in float32 (see above).
EMA_DOUBLINGS = 6
# Router calibration: draws of unit-RMS states, the distribution an RMSNorm-ed
# random embedding gives at initialization.
CALIBRATION_STATES = 4096
# Spread of a unary router's initial logits. At 2, the rate of p > 1/2 and the
# mean of p nearly agree, so eq 10 and the two-sided loss both start satisfied.
UNARY_LOGIT_STD = 2.0
# Dynamo's per-code-object limit. Blocks share a code object and KDA's kernel
# boundary splits their frames, so entries multiply: blocks x stage lengths x
# grad modes. Past it dynamo would silently run eagerly, so that is an error.
RECOMPILE_LIMIT = 4096
_LAYOUT = re.compile(r"([kKaAtT])(\d+)")
STRAY_BYTE = re.compile("[\udc80-\udcff]")


def parse_layout(spec: str) -> tuple[tuple[str, bool], ...]:
    """``"a1k4"`` -> ``(mixer, mlp)`` per layer. Mixers: ``k`` KDA, ``a``
    sliding-window attention, ``t`` global attention. Uppercase adds an MLP,
    as in upstream's ``[mMtT]`` layouts."""
    if _LAYOUT.sub("", spec):
        raise ValueError(f"bad layout {spec!r}: expected repeated <mixer><count> with mixer in kKaAtT")
    return tuple((m.lower(), m.isupper()) for m, n in _LAYOUT.findall(spec) for _ in range(int(n)))


@dataclass(frozen=True)
class StackConfig:
    """Mixer settings shared by one stage's layers."""

    dim: int
    head_dim: int = 128
    kda_heads: int = 2
    mlp_hidden: int = 0  # 0 means 4 * dim
    window: int = 1024
    nope: bool = True  # global attention carries no position encoding, as in KDA8

    def __post_init__(self):
        if self.dim % self.head_dim:
            raise ValueError(f"dim {self.dim} must be a multiple of head_dim {self.head_dim}")


@dataclass(frozen=True)
class StageConfig:
    """One dynamic chunking stage, outermost first."""

    dim: int
    encoder: str
    decoder: str
    target: float  # N^s: nominal elements of this stage per chunk
    kda_heads: int = 2
    window: int = 1024
    # A stack only the router reads, on the bare byte embedding, so that its
    # decisions need not come from the encoder's state or its n-grams. Byte stage only.
    router_encoder: str = ""

    @property
    def stack(self) -> StackConfig:
        return StackConfig(self.dim, kda_heads=self.kda_heads, window=self.window)


@dataclass(frozen=True)
class MainConfig:
    """The innermost network. Defaults are the measured KDA8 base."""

    dim: int = 512
    layout: str = "k3T1k3T1"
    kda_heads: int = 3
    mlp_hidden: int = 2070

    @property
    def stack(self) -> StackConfig:
        return StackConfig(self.dim, kda_heads=self.kda_heads, mlp_hidden=self.mlp_hidden)


@dataclass(frozen=True)
class HNetConfig:
    stages: tuple[StageConfig, ...]
    main: MainConfig = field(default_factory=MainConfig)
    seq_len: int = 8192
    # H-Net's cosine of consecutive states (``pair``), an end-of-chunk
    # classifier on the current state (``unary``), the cosine of two views of the
    # current state (``self``), a chunk every ``target`` bytes (``stride``), a
    # chunk after each non-word byte (``word``), or a chunk where a head on the
    # detached state is most uncertain of the next byte (``entropy``).
    router: str = "pair"
    # Before the first chunk: position 0 always fires (``forced``), or it may
    # not and a learned vector stands in for the state (``start``).
    first: str = "forced"
    # ``same``: fire at t, select h_t, usable at t. ``delayed``: usable from
    # t + 1. ``previous``: decide at t, select h_{t-1} (v1's reading of a
    # boundary as the first byte of the next chunk; Hwang's negative control).
    alignment: str = "same"
    pool: str = "end"
    dechunk: str = "ema"
    confidence: str = "ste"
    # How a stage keeps its chunk rate. ``loss``: the ratio loss, which competes
    # with prediction on the router's weights. ``threshold``: the rate is a budget,
    # the level the batch's logits must clear, and only prediction trains the router.
    rate_control: str = "loss"
    ratio_form: str = "eq10"
    ratio_scope: str = "batch"
    ratio_weight: float = 0.03
    # Hard per-row bound on chunk slots, as a fraction of the stage's length.
    max_chunk_fraction: float = 0.5
    ngram_orders: tuple[int, ...] = ()
    ngram_buckets: int = 65_536
    lr_mode: str = "uniform"
    # How adjacent stages connect. ``pad``: upstream's learned suffix going in,
    # truncation coming out, added once beside a zero-init residual. ``project``:
    # a linear lift going in, and the whole state injected before every decoder
    # block, with the encoder's state as the decoder's input.
    coupling: str = "pad"
    # log2 rows of each hashed string memory at the byte stage (0 means none).
    memory_bits: int = 0
    # Who names a table's rows: a hash of the chunk's string, or the byte state's
    # nearest codes (`LearnedKeys`), so the model decides what counts as the same.
    memory_keys: str = "hash"

    def __post_init__(self):
        for name, value, allowed in (
            ("router", self.router, ROUTERS),
            ("first", self.first, FIRST),
            ("alignment", self.alignment, ALIGNMENTS),
            ("memory_keys", self.memory_keys, MEMORY_KEYS),
            ("pool", self.pool, POOLS),
            ("dechunk", self.dechunk, DECHUNKS),
            ("confidence", self.confidence, CONFIDENCES),
            ("rate_control", self.rate_control, RATE_CONTROLS),
            ("ratio_form", self.ratio_form, RATIO_FORMS),
            ("ratio_scope", self.ratio_scope, RATIO_SCOPES),
            ("lr_mode", self.lr_mode, LR_MODES),
            ("coupling", self.coupling, COUPLINGS),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not self.stages:
            raise ValueError("an H-Net needs at least one chunking stage")
        if self.alignment == "delayed" and self.first != "start":
            raise ValueError("delayed alignment has no chunk at position 0, so it needs first='start'")
        if self.rate_control == "threshold" and self.router != "unary":
            raise ValueError("a threshold moves a classifier's logits; only the unary router has them")
        if self.router in (*RULE_ROUTERS, "entropy", "surprise", "model_surprise") and (len(self.stages) > 1 or self.stages[0].router_encoder):
            raise ValueError(f"the {self.router} router decides from the byte stage's own bytes or state")
        if self.pool == "attn" and self.alignment != "same":
            raise ValueError("the attention pool reads a chunk's bytes through the route of the 'same' alignment")
        if self.pool != "end" and self.alignment == "previous":
            raise ValueError("pooling is defined over whole chunks; 'previous' moves only the selected end")
        if self.memory_bits and (self.coupling != "project" or self.alignment != "same"):
            raise ValueError("string memory reads the routed state and the chunk a firing byte closes: it needs project coupling and same alignment")
        dims = [s.dim for s in self.stages] + [self.main.dim]
        if dims != sorted(dims):
            raise ValueError(f"stage widths must not shrink inward: {dims}")
        for stage in self.stages:
            if stage.target <= 1:
                raise ValueError("a chunking target must exceed 1")
            parse_layout(stage.encoder), parse_layout(stage.decoder), parse_layout(stage.router_encoder)
        if any(stage.router_encoder for stage in self.stages[1:]):
            raise ValueError("router_encoder reads bytes, so only the byte stage can have one")
        parse_layout(self.main.layout)
        if not 0 < self.max_chunk_fraction <= 1:
            raise ValueError("max_chunk_fraction must be in (0, 1]")

    @property
    def nominal_bytes_per_chunk(self) -> float:
        return math.prod(s.target for s in self.stages)


def capacity_grid(limit: int) -> tuple[int, ...]:
    """Admissible stage lengths up to ``limit``: multiples of 64 (the KDA and
    flex tile), about 2**(1/8) apart once that exceeds the tile, so rounding
    wastes under 9% at long lengths (up to half at the shortest) and a run
    compiles a bounded number of graphs."""
    grid = [64]
    while grid[-1] < limit:
        grid.append(min(limit, 64 * math.ceil(grid[-1] * 2**0.125 / 64)))
    return tuple(grid)


def chunk_slots(length: int, fraction: float) -> int:
    """The per-row guard on chunks of a stage with ``length`` elements."""
    return max(64, min(length, 64 * math.ceil(length * fraction / 64)))


def stage_lr_scales(config: HNetConfig, mode: str) -> tuple[float, ...]:
    """lambda^s per stage (outermost first) with the main network last.

    ``eq11``: paper Appendix C,
    ``sqrt(N_GPT * (prod_{i>=s} N^i / prod_i N^i) * (D^S / D^s))``. It sets LR
    proportional to sqrt(batch) and inverse sqrt(width), and the paper calls it
    a heuristic. ``batch_only`` drops the width term. Both are normalized so
    the main network keeps the recipe's rate, since Muon's and Adam's base rates
    here were measured on the main network alone.
    """
    S = len(config.stages)
    if mode == "uniform":
        return (1.0,) * (S + 1)
    targets = [s.target for s in config.stages] + [1.0]
    dims = [s.dim for s in config.stages] + [config.main.dim]
    total = math.prod(targets)
    raw = []
    for s in range(S + 1):
        batch = N_GPT * math.prod(targets[s:]) / total
        raw.append(math.sqrt(batch * (dims[S] / dims[s] if mode == "eq11" else 1.0)))
    return tuple(r / raw[-1] for r in raw)


class Block(nn.Module):
    """Prenorm mixer and optional MLP; names match the KDA8 trunk's blocks."""

    def __init__(self, config: StackConfig, mixer: str, mlp: bool):
        super().__init__()
        self.windowed = mixer == "a"
        self.norm1 = RMSNorm(config.dim)
        if mixer == "k":
            self.attn = KimiDeltaAttention(config.dim, config.head_dim, config.kda_heads)
        elif mixer == "a":
            self.attn = LocalAttention(config.dim, config.head_dim)
        else:
            self.attn = CausalSelfAttention(config.dim, config.head_dim, config.nope)
        self.mlp = ReluSquaredMLP(config.dim, config.mlp_hidden or 4 * config.dim) if mlp else None
        self.norm2 = RMSNorm(config.dim) if mlp else None

    def forward(self, x: Tensor, mask: BlockMask | None) -> Tensor:
        h = self.norm1(x)
        x = x + (self.attn(h, mask) if self.windowed else self.attn(h))
        if self.mlp is not None:
            x = x + self.mlp(self.norm2(x))
        return x


class Isotropic(nn.Module):
    """A layer stack that ends in RMSNorm, upstream's norm balance."""

    def __init__(self, config: StackConfig, layout: str):
        super().__init__()
        self.blocks = nn.ModuleList(Block(config, mixer, mlp) for mixer, mlp in parse_layout(layout))
        self.final_norm = RMSNorm(config.dim)
        self.windowed = any(block.windowed for block in self.blocks)
        self.window = config.window

    def forward(self, x: Tensor, mask: BlockMask | None) -> Tensor:
        for block in self.blocks:
            x = block(x, mask)
        return self.final_norm(x)


class InjectedStack(Isotropic):
    """A decoder that reads the inner state before every block, each through its
    own projection, as `pretraining.hbyte`'s byte decoder does."""

    def __init__(self, config: StackConfig, layout: str, inner_dim: int):
        super().__init__(config, layout)
        self.inject = nn.ModuleList(Linear(inner_dim, config.dim, bias=False) for _ in self.blocks)

    def forward(self, x: Tensor, mask: BlockMask | None, inner: Tensor) -> Tensor:
        for inject, block in zip(self.inject, self.blocks):
            x = block(x + inject(inner), mask)
        return self.final_norm(x)


class Lift(nn.Module):
    """Selected states into the next stage's width, on its input scale."""

    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.proj = Linear(dim, inner_dim, bias=False)
        self.norm = RMSNorm(inner_dim)

    def forward(self, selected: Tensor, memory: Tensor | None) -> Tensor:
        x = self.proj(selected)
        return self.norm(x if memory is None else x + memory.type_as(x))


class LearnedKeys(nn.Module):
    """A table's row from the byte state: the state's parts each take their nearest
    code, and the row is the combination. Online k-means moves the codes, with no
    gradient, and a code nothing reads restarts on a state. Row 0 stays the empty
    prefix. Reads nothing later than the state it names."""

    PARTS = 3
    DECAY = 0.995

    def __init__(self, bits: int, dim: int):
        super().__init__()
        if bits % self.PARTS:
            raise ValueError(f"memory_bits must split into {self.PARTS} parts")
        self.codes = 1 << bits // self.PARTS
        self.part_dim = dim // self.PARTS
        self.register_buffer("codebook", torch.zeros(self.PARTS, self.codes, self.part_dim))
        self.register_buffer("counts", torch.zeros(self.PARTS, self.codes))
        self.register_buffer("sums", torch.zeros(self.PARTS, self.codes, self.part_dim))
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("radix", self.codes ** torch.arange(self.PARTS))

    def split(self, h: Tensor) -> Tensor:
        return h.detach().float()[..., : self.PARTS * self.part_dim].view(*h.shape[:2], self.PARTS, self.part_dim)

    def nearest(self, h: Tensor) -> Tensor:
        scores = (self.split(h).unsqueeze(-2) @ self.codebook.transpose(-1, -2)).squeeze(-2)
        return (self.codebook.square().sum(-1) - 2 * scores).argmin(-1)

    def forward(self, h: Tensor) -> Tensor:
        with torch.autocast(h.device.type, enabled=False):
            return 1 + (self.nearest(h) * self.radix).sum(-1)

    @torch.no_grad()
    def update(self, h: Tensor) -> None:
        with torch.autocast(h.device.type, enabled=False):
            states = self.split(h).flatten(0, 1)  # (N, parts, part_dim)
            drawn = states[torch.randint(states.size(0), (self.codes,), device=h.device)].transpose(0, 1)
            if not self.ready:
                self.codebook.copy_(drawn)
                self.sums.copy_(drawn)
                self.counts.fill_(1)
                self.ready.fill_(True)
            codes = self.nearest(h).flatten(0, 1).unsqueeze(-1)  # (N, parts, 1)
            count = states.new_zeros(self.codes, self.PARTS).scatter_add(0, codes.squeeze(-1), states.new_ones(codes.shape[:2])).t()
            total = states.new_zeros(self.codes, self.PARTS, self.part_dim).scatter_add(
                0, codes.expand_as(states), states
            ).transpose(0, 1)
            self.counts.lerp_(count, 1 - self.DECAY)
            self.sums.lerp_(total, 1 - self.DECAY)
            live = self.counts >= 1
            self.codebook.copy_(torch.where(live.unsqueeze(-1), self.sums / self.counts.clamp(min=1e-6).unsqueeze(-1), drawn))
            self.sums.copy_(torch.where(live.unsqueeze(-1), self.sums, drawn))
            self.counts.copy_(torch.where(live, self.counts, 1))


class StringMemory(nn.Module):
    """Hashed tables of the strings a router's chunks spell, as in
    `pretraining.hbyte`: the inner network reads each completed chunk, and the
    decoder and a readout read the current chunk's prefix. A hash names a string
    wherever the boundaries fall, so a table stays meaningful as the router moves.
    Row 0 is the empty prefix just after an end."""

    def __init__(self, bits: int, dim: int, inner_dim: int, keys: str = "hash"):
        super().__init__()
        rows = (1 << bits) + 1
        self.bits = bits
        self.keys = LearnedKeys(bits, dim) if keys == "learned" else None
        # bf16 storage, like the other lookup tables.
        self.chunk_embed = nn.Embedding(rows, inner_dim).bfloat16()
        self.chunk_gain = nn.Parameter(torch.zeros(inner_dim))
        self.prefix_embed = nn.Embedding(rows, dim).bfloat16()
        self.prefix_gain = nn.Parameter(torch.zeros(dim))
        self.prefix_out = nn.Embedding(rows, inner_dim).bfloat16()
        self.prefix_head = Linear(inner_dim, BYTE_VOCAB, bias=False)

    def read_chunk(self, ids: Tensor) -> Tensor:
        return self.chunk_gain * self.chunk_embed(ids).float()

    def read_prefix(self, ids: Tensor) -> Tensor:
        return self.prefix_gain * self.prefix_embed(ids).float()

    def logits(self, inner: Tensor, ids: Tensor) -> Tensor:
        """A readout of the inner state chosen by the prefix so far."""
        return self.prefix_head(inner * self.prefix_out(ids).type_as(inner))


def cosine_probability(a: Tensor, b: Tensor) -> Tensor:
    return ((1 - F.cosine_similarity(a, b, dim=-1)) / 2).clamp(0, 1)


class PairRouter(nn.Module):
    """v1: ``p_t = (1 - cos(q h_{t-1}, k h_t)) / 2`` with identity q, k, as in
    upstream's code. With ``first='start'`` position 0 compares against a
    learned vector instead of being forced."""

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.query = Linear(dim, dim, bias=False)
        self.key = Linear(dim, dim, bias=False)
        self.start_query = nn.Parameter(torch.zeros(dim)) if first == "start" else None

    def forward(self, h: Tensor) -> Tensor:
        q, k = self.query(h).float(), self.key(h).float()
        p = cosine_probability(q[:, :-1], k[:, 1:])
        if self.start_query is None:
            return torch.cat([p.new_ones(p.size(0), 1), p], 1)
        first = cosine_probability(self.start_query.float().expand(p.size(0), 1, -1), k[:, :1])
        return torch.cat([first, p], 1)

    @torch.no_grad()
    def reset(self) -> None:
        self.query.weight.copy_(torch.eye(self.query.weight.size(0)))
        self.key.weight.copy_(torch.eye(self.key.weight.size(0)))
        if self.start_query is not None:
            self.start_query.normal_()


def calibration_states(dim: int, device) -> Tensor:
    h = torch.randn(CALIBRATION_STATES, dim, device=device)
    return h / h.square().mean(-1, keepdim=True).sqrt()


class UnaryRouter(nn.Module):
    """An end-of-chunk classifier on the current state, ``sigmoid(MLP(h_t))``.
    It starts firing at the target rate with both modes of p populated, so the
    first steps neither run a main network over half the row nor starve it."""

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.forced = first == "forced"
        self.target = target
        self.hidden = Linear(dim, dim // 2)
        self.out = Linear(dim // 2, 1)
        self.register_buffer("threshold", None)

    def forward(self, h: Tensor) -> Tensor:
        logits = self.out(self.hidden(h).relu().square()).float().squeeze(-1)
        if self.threshold is not None:
            logits = logits - self.threshold
        p = torch.sigmoid(logits)
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    @torch.no_grad()
    def reset(self) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        normal_init(self.out.weight)
        self.out.bias.zero_()
        h = calibration_states(self.hidden.weight.size(1), self.out.weight.device)
        logits = self.out(self.hidden(h).relu().square()).squeeze(-1)
        scale = UNARY_LOGIT_STD / logits.std()
        self.out.weight.mul_(scale)
        self.out.bias.fill_(-(scale * logits).quantile(1 - 1 / self.target).item())


class SelfRouter(nn.Module):
    """``p_t = (1 - cos(f h_t, g h_t)) / 2``: the cosine's bias without reading
    any other position. With ``f = I`` and ``g = c I + W``, a state fires when
    ``c < -h'Wh / h'h``, so ``c`` is the quantile that fires at the target rate."""

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.forced = first == "forced"
        self.target = target
        self.f = Linear(dim, dim, bias=False)
        self.g = Linear(dim, dim, bias=False)

    def forward(self, h: Tensor) -> Tensor:
        p = cosine_probability(self.f(h).float(), self.g(h).float())
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    @torch.no_grad()
    def reset(self) -> None:
        dim = self.f.weight.size(0)
        w = torch.empty_like(self.g.weight).normal_(std=1 / dim**0.5)
        h = calibration_states(dim, w.device)
        crossing = -(h * (h @ w.T)).sum(-1) / h.square().sum(-1)
        identity = torch.eye(dim, device=w.device)
        self.f.weight.copy_(identity)
        self.g.weight.copy_(crossing.quantile(1 - 1 / self.target) * identity + w)


class StrideRouter(nn.Module):
    """A chunk every ``target`` bytes, whatever they are."""

    reads_bytes = True
    threshold = None

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.forced = first == "forced"
        self.stride = round(target)

    def forward(self, inputs: Tensor) -> Tensor:
        fires = torch.arange(inputs.size(1), device=inputs.device) % self.stride == self.stride - 1
        p = fires.float().expand(inputs.size(0), -1)
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    def reset(self) -> None:
        pass


class WordRouter(nn.Module):
    """A chunk after each byte outside ASCII word characters and UTF-8. Its rate is
    the text's, so ``target`` plays no part."""

    reads_bytes = True
    threshold = None

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.forced = first == "forced"
        word = [c >= 128 and c < 256 or chr(c).isascii() and (chr(c).isalnum() or c == 95) for c in range(BYTE_VOCAB)]
        self.register_buffer("fires", ~torch.tensor(word), persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        p = self.fires[inputs].float()
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    def reset(self) -> None:
        pass


class BpeRouter(nn.Module):
    """A chunk at each end of a GPT-2 token, end-of-text its own: the control's
    atoms as this network's cuts. BPE reads later bytes to decide a merge, so this
    is an oracle, a bound on what placement can buy and never a model to deploy;
    ``delayed`` alignment removes most of what a cut tells the byte after it."""

    reads_bytes = True
    threshold = None
    REMEMBERED_ROWS = 4096

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        from transformers import GPT2TokenizerFast

        self.forced = first == "forced"
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True).backend_tokenizer
        self.remembered: dict[bytes, np.ndarray] = {}

    def token_ends(self, rows: list[np.ndarray]) -> list[np.ndarray]:
        texts, ends = [], []
        for row in rows:
            eot = row == BYTE_EOT
            # surrogateescape keeps one character per stray byte, as a row's edge can split a character.
            text = np.where(eot, ord("\n"), row).astype(np.uint8).tobytes().decode("utf-8", "surrogateescape")
            widths = [1] * len(text) if text.isascii() else [len(c.encode("utf-8", "surrogateescape")) for c in text]
            ends.append(np.cumsum(widths))
            texts.append(STRAY_BYTE.sub("\ufffd", text))
        out = []
        for row, encoding, end in zip(rows, self.tokenizer.encode_batch(texts, add_special_tokens=False), ends):
            fires = np.zeros(row.size, dtype=bool)
            fires[end[np.array([stop for _, stop in encoding.offsets], dtype=np.int64) - 1] - 1] = True
            eot = row == BYTE_EOT
            fires |= eot | np.append(eot[1:], False)
            out.append(fires)
        return out

    def forward(self, inputs: Tensor) -> Tensor:
        rows = list(inputs.cpu().numpy())
        keys = [row.tobytes() for row in rows]
        missing = {key: row for key, row in zip(keys, rows) if key not in self.remembered}
        if len(self.remembered) + len(missing) > self.REMEMBERED_ROWS:
            self.remembered = {}
            missing = dict(zip(keys, rows))
        self.remembered.update(zip(missing, self.token_ends(list(missing.values()))))
        p = torch.from_numpy(np.stack([self.remembered[key] for key in keys])).to(inputs.device).float()
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    def reset(self) -> None:
        pass


class EntropyRouter(nn.Module):
    """A chunk where the next byte is most uncertain, at the level the batch's
    entropies must clear to meet the budget: the blog's BLT-like baseline, except
    that its predictor trains online on the same encoder's state. The state is
    detached, so the encoder has no second objective, and the decision is hard, so
    no loss reaches the router through a chunk."""

    reads_bytes = False

    def __init__(self, dim: int, target: float, first: str):
        super().__init__()
        self.forced = first == "forced"
        self.target = target
        self.hidden = Linear(dim, dim)
        self.out = Linear(dim, BYTE_VOCAB)
        self.register_buffer("threshold", torch.zeros(()))

    def predict(self, h: Tensor) -> Tensor:
        return self.out(self.hidden(h.detach()).relu()).float()

    def entropy(self, h: Tensor) -> Tensor:
        logp = self.predict(h).log_softmax(-1)
        return -(logp.exp() * logp).sum(-1)

    def loss(self, h: Tensor, inputs: Tensor, valid: Tensor) -> Tensor:
        """Mean CE of the next byte; the row's last byte has none to predict."""
        nll = F.cross_entropy(self.predict(h[:, :-1]).flatten(0, 1), inputs[:, 1:].flatten(), reduction="none")
        scored = valid[:, :-1]
        return torch.where(scored.flatten(), nll, 0).sum() / scored.sum().clamp(min=1)

    level = entropy

    def forward(self, h: Tensor) -> Tensor:
        p = (self.entropy(h) > self.threshold).float()
        return torch.cat([p.new_ones(p.size(0), 1), p[:, 1:]], 1) if self.forced else p

    @torch.no_grad()
    def reset(self) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        normal_init(self.out.weight)
        self.out.bias.zero_()
        h = calibration_states(self.hidden.weight.size(1), self.out.weight.device)
        self.threshold.copy_(self.entropy(h).quantile(1 - 1 / self.target))


class SurpriseRouter(EntropyRouter):
    """A chunk once its bytes have spent a budget of realised surprise, the nats
    the same online predictor lost on each of them. A main step costs the same
    whatever it reads, so each should read about as much: predictable strings
    run long and surprising ones split, and two parses of one string fall into
    step. ``threshold`` holds the budget, which the rate fixes: mean surprise
    times bytes per chunk."""

    def __init__(self, dim: int, target: float, first: str):
        super().__init__(dim, target, first)
        self.register_buffer("byte_rate", torch.zeros(BYTE_VOCAB))

    def level(self, h: Tensor, inputs: Tensor) -> Tensor:
        """Each byte's surprise, known once it has been read; nothing predicts the first."""
        surprise = F.cross_entropy(self.predict(h[:, :-1]).flatten(0, 1), inputs[:, 1:].flatten(), reduction="none")
        surprise = surprise.view(h.size(0), -1)
        return torch.cat([surprise.new_full((h.size(0), 1), math.log(BYTE_VOCAB)), surprise], 1)

    def forward(self, level: Tensor) -> Tensor:
        """The parse, without a loop over bytes. From each byte a chunk could start at,
        ``jump`` is the byte the next one would, and doubling it marks those the row's
        parse reaches. A cut depends only on the surprise up to it."""
        B, T = level.shape
        spent = level.double().cumsum(1)
        stop = torch.searchsorted(spent, F.pad(spent, (1, 0)) + self.threshold.double())
        jump = torch.cat([stop + 1, stop.new_full((B, 1), T + 1)], 1)
        reached = stop.new_zeros(B, T + 2)
        reached[:, 1 if self.forced else 0] = 1
        for _ in range(math.ceil(math.log2(T + 2))):
            reached = reached.scatter_reduce(1, jump, reached, "amax")
            jump = jump.gather(1, jump)
        return reached[:, 1 : T + 1].float()

    @torch.no_grad()
    def calibrate(self, level: Tensor, rate: Tensor | None = None) -> None:
        """A chunk overshoots its budget by a byte's part; the last step's ``rate`` says how far."""
        mean = level.mean()
        over = mean / rate.clamp(min=1e-3) - self.threshold if rate is not None else 0.0
        self.threshold.copy_((mean * self.target - over).clamp(min=mean))

    @torch.no_grad()
    def reset(self) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        normal_init(self.out.weight)
        self.out.bias.zero_()
        self.threshold.fill_(math.log(BYTE_VOCAB) * self.target)


class ModelSurpriseRouter(SurpriseRouter):
    """The same parse, spending what the whole network lost on each byte. Training
    has that loss for every byte already, so a small head on the detached state
    learns to read it once the byte is in: no pass of main or the decoder of its
    own, and no counterfactual. It starts level, as an even stride."""

    def __init__(self, dim: int, target: float, first: str):
        super().__init__(dim, target, first)
        self.out = Linear(dim, 1)

    def level(self, h: Tensor, inputs: Tensor) -> Tensor:
        with torch.autocast(h.device.type, enabled=False):
            return F.softplus(self.out(self.hidden(h.detach().float()).relu()).squeeze(-1))

    def loss(self, h: Tensor, inputs: Tensor, nll: Tensor, valid: Tensor) -> Tensor:
        """Output ``t`` was scored on byte ``t + 1``, the one state ``t + 1`` has just read."""
        error = (self.level(h[:, 1:], inputs[:, 1:]) - nll[:, :-1].detach().float()).square()
        scored = valid[:, :-1]
        return torch.where(scored, error, 0).sum() / scored.sum().clamp(min=1)

    @torch.no_grad()
    def reset(self) -> None:
        normal_init(self.hidden.weight)
        self.hidden.bias.zero_()
        self.out.weight.zero_()
        self.out.bias.zero_()
        self.threshold.fill_(math.log(2) * self.target)


ROUTER_TYPES = {
    "pair": PairRouter,
    "unary": UnaryRouter,
    "self": SelfRouter,
    "stride": StrideRouter,
    "word": WordRouter,
    "bpe": BpeRouter,
    "entropy": EntropyRouter,
    "surprise": SurpriseRouter,
    "model_surprise": ModelSurpriseRouter,
}


@dataclass(frozen=True)
class BatchRate:
    """Per row, the ratio statistics of the batch that row's scope is, when the row
    now runs among others."""

    fired: Tensor
    mean_p: Tensor
    elements: Tensor


def ratio_loss(p: Tensor, valid: Tensor, target: float, form: str, scope: str, batch: BatchRate | None = None) -> Tensor:
    """Paper eq 10, ``N/(N-1) * ((N-1) F G + (1-F)(1-G))`` with F = rate of
    ``p > 0.5`` (no gradient) and G = mean p; or a two-sided ``(N (G - 1/N))**2``.
    ``ceiling`` is eq 10's gradient on G above the budget and none below it, so
    under the budget only prediction moves the router.
    ``batch`` takes F and G over the microbatch, ``row`` per row, then means.

    With ``batch``, each row's F and G are those of the microbatch it was dealt to.
    A batch's loss is linear in each row's share of G (the square by its tangent),
    so summed over rows this has that loss's value and gradient wherever rows run."""
    if batch is not None:
        g = torch.where(valid, p, 0).sum(1) * p.size(0) / batch.elements
        if form == "two_sided":
            error = target * batch.mean_p - 1
            return (error.square() + 2 * target * error * (g - batch.mean_p)).mean()
        f = batch.fired
        if form == "ceiling":
            return (target / (target - 1) * (target * f - 1).clamp(min=0) * g).mean()
        return (target / (target - 1) * ((target - 1) * f * g + (1 - f) * (1 - g))).mean()
    dim = None if scope == "batch" else 1
    n = valid.sum(dim=dim).clamp(min=1).float()
    g = torch.where(valid, p, 0).sum(dim=dim) / n
    if form == "two_sided":
        return (target * g - 1).square().mean()
    f = (p.detach() > 0.5).logical_and(valid).sum(dim=dim) / n
    if form == "ceiling":
        return (target / (target - 1) * (target * f - 1).clamp(min=0) * g).mean()
    return (target / (target - 1) * ((target - 1) * f * g + (1 - f) * (1 - g))).mean()


def ema_chunks(z: Tensor, weight: Tensor, initial: Tensor | None = None) -> Tensor:
    """``out_k = w_k z_k + (1 - w_k) out_{k-1}``, ``out_{-1} = initial or 0``.

    Exact when every ``w_k >= 1/2`` (see the module docstring); a static number
    of doublings keeps one graph per length."""
    a = (1 - weight).unsqueeze(-1)
    b = weight.unsqueeze(-1) * z.float()
    if initial is not None:
        b = torch.cat([b[:, :1] + a[:, :1] * initial.float(), b[:, 1:]], 1)
    for i in range(min(EMA_DOUBLINGS, math.ceil(math.log2(z.size(1))))):
        s = 1 << i
        b = torch.cat([b[:, :s], b[:, s:] + a[:, s:] * b[:, :-s]], 1)
        a = torch.cat([a[:, :s], a[:, s:] * a[:, :-s]], 1)
    return b.type_as(z)


@dataclass
class Chunks:
    """Where the chunks of a row end and what each position may read.

    ``route[b, t]`` indexes ``[start, chunk_0, chunk_1, ...]``.
    """

    end_index: Tensor  # (B, K) position selected for each slot
    valid: Tensor  # (B, K) real slots; the rest are trailing padding
    route: Tensor  # (B, L)
    prefix_id: Tensor | None = None  # (B, L) the string memory's row, when there is one


def chunks_from_ends(ends: Tensor, capacity: int, alignment: str) -> Chunks:
    """Layout of a causal end mask with at most ``capacity`` ends per row."""
    B, L = ends.shape
    t = torch.arange(L, device=ends.device)
    route = ends.long().cumsum(1)
    # Non-ends scatter into a discarded extra column.
    slot = torch.where(ends, route - 1, capacity)
    end_index = torch.zeros(B, capacity + 1, dtype=torch.long, device=ends.device)
    end_index = end_index.scatter(1, slot, t.expand(B, -1))[:, :capacity]
    valid = torch.arange(capacity, device=ends.device) < route[:, -1:]
    if alignment == "delayed":
        route = F.pad(route, (1, 0))[:, :-1]
    return Chunks(end_index, valid, route)


def pool_chunks(h: Tensor, ends: Tensor, chunks: Chunks, mode: str, alignment: str) -> Tensor:
    """Each slot's vector: the selected state, or the mean over its chunk."""
    index = chunks.end_index
    if alignment == "previous":
        index = (index - 1).clamp(min=0)
    selected = torch.gather(h, 1, index.unsqueeze(-1).expand(-1, -1, h.size(-1)))
    if mode == "end":
        return selected
    total = h.float().cumsum(1)
    upto = torch.gather(total, 1, index.unsqueeze(-1).expand(-1, -1, h.size(-1)))
    before = F.pad(upto, (0, 0, 1, 0))[:, :-1]
    length = (index - F.pad(index, (1, 0), value=-1)[:, :-1]).clamp(min=1).unsqueeze(-1)
    return torch.where(chunks.valid.unsqueeze(-1), (upto - before) / length, selected.float()).type_as(h)


class ChunkPool(nn.Module):
    """What a chunk's own bytes add to its end state: a learned attention over
    them. An end state is all of a row's history seen through one position, so
    the same word arrives differently each time; this reads the word. The score
    and value start at zero, so a fresh model is exactly the ``end`` model."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = Linear(dim, 1)
        self.value = Linear(dim, dim)

    def forward(self, h: Tensor, ends: Tensor, route: Tensor, valid: Tensor) -> Tensor:
        B, _, d = h.shape
        K = valid.size(1)
        # A firing byte closes the chunk before its route. Bytes past the last
        # slot go to a discarded extra one.
        slot = route - ends.long()
        score = self.score(h).squeeze(-1).float()
        top = score.new_full((B, K + 1), -math.inf).scatter_reduce(1, slot, score.detach(), "amax")
        weight = (score - top.gather(1, slot)).exp()
        total = weight.new_zeros(B, K + 1).scatter_add(1, slot, weight)
        mixed = weight.new_zeros(B, K + 1, d).scatter_add(1, slot.unsqueeze(-1).expand(-1, -1, d), weight.unsqueeze(-1) * self.value(h).float())
        mixed = mixed / total.clamp(min=1e-3).unsqueeze(-1)
        return (mixed[:, :K] * valid.unsqueeze(-1)).type_as(h)


class Merge(nn.Module):
    """Dechunk, confidence and residual: everything between the inner network's
    output and the decoder."""

    def __init__(self, dim: int, config: HNetConfig):
        super().__init__()
        self.dechunk, self.confidence = config.dechunk, config.confidence
        pad = config.coupling == "pad"
        self.residual = Linear(dim, dim) if pad else None
        self.norm = None if pad else RMSNorm(dim)
        self.start = nn.Parameter(torch.zeros(dim)) if config.first == "start" else None

    def forward(self, z: Tensor, weight: Tensor, route: Tensor, c: Tensor, h: Tensor) -> Tensor:
        B, _, d = z.shape
        start = None if self.start is None else self.start.expand(B, 1, -1)
        if self.dechunk == "ema":
            z = ema_chunks(z, weight, start)
        first = z.new_zeros(B, 1, d) if start is None else start.type_as(z)
        g = torch.gather(torch.cat([first, z], 1), 1, route.unsqueeze(-1).expand(-1, -1, d))
        if self.norm is not None:
            g = self.norm(g)
        if self.confidence == "ste":  # forward value exactly unchanged
            g = g + (c - c.detach()).unsqueeze(-1).type_as(g) * g
        elif self.confidence == "direct":
            g = g * c.unsqueeze(-1).type_as(g)
        return g if self.residual is None else g + self.residual(h)


class Stage(nn.Module):
    def __init__(self, stage: StageConfig, inner_dim: int, config: HNetConfig):
        super().__init__()
        self.config = stage
        self.encoder = Isotropic(stage.stack, stage.encoder)
        self.router_encoder = Isotropic(stage.stack, stage.router_encoder) if stage.router_encoder else None
        self.router = ROUTER_TYPES[config.router](stage.dim, stage.target, config.first)
        self.pool = ChunkPool(stage.dim) if config.pool == "attn" else None
        if config.rate_control == "threshold":
            self.router.threshold = torch.zeros(())
        project = config.coupling == "project"
        self.merge = Merge(inner_dim if project else stage.dim, config)
        self.decoder = InjectedStack(stage.stack, stage.decoder, inner_dim) if project else Isotropic(stage.stack, stage.decoder)
        self.lift = Lift(stage.dim, inner_dim) if project else None
        # Upstream's pad_dimension: a shared learned suffix when width grows.
        self.pad = nn.Parameter(torch.zeros(inner_dim - stage.dim)) if not project and inner_dim > stage.dim else None


@dataclass
class StageTrace:
    """One stage's decisions in the last forward, for telemetry."""

    p: Tensor
    ends: Tensor
    natural: Tensor
    valid: Tensor
    capacity: int
    length: int
    chunks: Chunks


class HNet(nn.Module):
    def __init__(self, config: HNetConfig):
        super().__init__()
        self.config = config
        d0 = config.stages[0].dim
        # bf16 storage, like the token reference's embedding table.
        self.byte_embed = nn.Embedding(BYTE_VOCAB, d0).bfloat16()
        self.ngram_embed = (
            nn.Embedding(len(config.ngram_orders) * config.ngram_buckets, d0).bfloat16() if config.ngram_orders else None
        )
        self.in_norm = RMSNorm(d0)
        dims = [s.dim for s in config.stages] + [config.main.dim]
        self.stages = nn.ModuleList(Stage(s, dims[i + 1], config) for i, s in enumerate(config.stages))
        self.main = Isotropic(config.main.stack, config.main.layout)
        self.memory = StringMemory(config.memory_bits, d0, dims[1], config.memory_keys) if config.memory_bits else None
        self.powers: dict[int, Tensor] = {}
        self.head = Linear(d0, BYTE_VOCAB)
        # A measuring router's auxiliary is its own head's fit, whole.
        rule = config.rate_control == "threshold" or config.router in RULE_ROUTERS
        self.aux_scale = 1.0 if config.router in ("entropy", "surprise", "model_surprise") else 0.0 if rule else config.ratio_weight
        self.aux_report = None  # the ratio loss is logged per stage in last_stats
        self.last_stats: dict[str, Tensor] = {}
        self.collect_stats = True  # the engine clears this on steps it will not log
        self.last_trace: list[StageTrace] = []
        self.surprise_seen: list[tuple[Tensor, Tensor, Tensor]] = []
        self.surprise_state: Tensor | None = None
        self.masks: dict[tuple[int, int], BlockMask] = {}
        self.compiled: dict[object, object] = {}
        self._compile = False
        self._graphs: set[tuple] = set()

    # -- compiled parts -----------------------------------------------------

    def compile_parts(self) -> None:
        """Compile on first use, one static graph per part and stage length."""
        import torch._dynamo.config as dynamo_config

        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, RECOMPILE_LIMIT)
        dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, RECOMPILE_LIMIT)
        dynamo_config.fail_on_recompile_limit_hit = True
        self._compile = True
        for s, stage in enumerate(self.stages):
            self.compiled[("encoder", s)] = torch.compile(stage.encoder, dynamic=False)
            # The oracle tokenizes on the host; the rest of its path stays compiled.
            self.compiled[("router", s)] = stage.router if isinstance(stage.router, BpeRouter) else torch.compile(stage.router, dynamic=False)
            if isinstance(stage.router, EntropyRouter):
                self.compiled[("router_level", s)] = torch.compile(stage.router.level, dynamic=False)
                self.compiled[("router_loss", s)] = torch.compile(stage.router.loss, dynamic=False)
            self.compiled[("merge", s)] = torch.compile(stage.merge, dynamic=False)
            if stage.pool is not None:
                self.compiled[("pool", s)] = torch.compile(stage.pool, dynamic=False)
            self.compiled[("decoder", s)] = torch.compile(stage.decoder, dynamic=False)
            if stage.lift is not None:
                self.compiled[("lift", s)] = torch.compile(stage.lift, dynamic=False)
            if stage.router_encoder is not None:
                self.compiled[("router_encoder", s)] = torch.compile(stage.router_encoder, dynamic=False)
                self.compiled[("bare_embed",)] = torch.compile(self.bare_embed, dynamic=False)
        if self.memory is not None:
            self.compiled[("chunk_memory",)] = torch.compile(self.memory.read_chunk, dynamic=False)
            self.compiled[("prefix_memory",)] = torch.compile(self.memory.read_prefix, dynamic=False)
            if self.memory.keys is not None:
                self.compiled[("memory_keys",)] = torch.compile(self.memory.keys, dynamic=False)
        self.compiled[("main",)] = torch.compile(self.main, dynamic=False)
        self.compiled[("embed",)] = torch.compile(self.embed, dynamic=False)
        self.compiled[("readout",)] = torch.compile(self.readout, dynamic=False)

    def graphs_compiled(self) -> int:
        return len(self._graphs)

    @staticmethod
    def grad_group(name: str) -> str:
        """Telemetry: per stage and part, the shares the paper's residual-dominance
        failure shows up in."""
        return ".".join(name.split(".")[:3]) if name.startswith("stages.") else name.split(".")[0]

    def part(self, key: tuple, length: int, default):
        if not self._compile:
            return default
        # Dynamo guards on grad mode, so evaluation compiles its own graphs.
        self._graphs.add((*key, length, torch.is_grad_enabled()))
        return self.compiled[key]

    def prepare(self, device, lengths: tuple[int, ...] = ()) -> None:
        """Masks of the byte stage's known lengths, outside any compiled
        region. Inner stages build theirs when a capacity first appears."""
        for length in {self.config.seq_len, *lengths}:
            self.mask_for(self.stages[0].encoder, length, device)
            self.mask_for(self.stages[0].decoder, length, device)

    def powers_for(self, length: int, device) -> Tensor:
        if length not in self.powers:
            self.powers[length] = prefix_powers(length, device)
        return self.powers[length]

    def mask_for(self, stack: Isotropic, length: int, device) -> BlockMask | None:
        if not stack.windowed:
            return None
        key = (stack.window, length)
        if key not in self.masks:
            self.masks[key] = sliding_window_mask(length, stack.window, device)
        return self.masks[key]

    # -- forward ------------------------------------------------------------

    def embed(self, inputs: Tensor) -> Tensor:
        h = self.byte_embed(inputs).float()
        if self.ngram_embed is not None:
            with torch.no_grad():
                ids = hashed_ngram_ids(inputs, self.config.ngram_orders, self.config.ngram_buckets)
            # A running sum lets Inductor fuse the gathers.
            for order_ids in ids.unbind(0):
                h = h + self.ngram_embed(order_ids).float()
        return self.in_norm(h).type_as(self.byte_embed.weight)

    def bare_embed(self, inputs: Tensor) -> Tensor:
        return self.in_norm(self.byte_embed(inputs).float()).type_as(self.byte_embed.weight)

    def route(self, s: int, h: Tensor | None, inputs: Tensor) -> Tensor:
        """End probabilities of stage ``s``, from its state or the router's own stack."""
        stage = self.stages[s]
        if stage.router_encoder is not None:
            T = inputs.size(1)
            bare = self.part(("bare_embed",), T, self.bare_embed)(inputs)
            h = self.part(("router_encoder", s), T, stage.router_encoder)(bare, self.mask_for(stage.router_encoder, T, inputs.device))
        if getattr(stage.router, "reads_bytes", False):
            return self.part(("router", s), inputs.size(1), stage.router)(inputs)
        if isinstance(stage.router, SurpriseRouter):
            level = self.part(("router_level", s), h.size(1), stage.router.level)(h, inputs)
            return self.part(("router", s), h.size(1), stage.router)(level)
        return self.part(("router", s), h.size(1), stage.router)(h)

    def encode(self, s: int, x: Tensor) -> Tensor:
        stage = self.stages[s]
        L = x.size(1)
        return self.part(("encoder", s), L, stage.encoder)(x, self.mask_for(stage.encoder, L, x.device))

    def byte_stage_probability(self, inputs: Tensor) -> Tensor:
        """The byte stage's ``p`` alone, which needs no main network."""
        own = self.stages[0].router_encoder is not None
        h = None if own else self.encode(0, self.part(("embed",), inputs.size(1), self.embed)(inputs))
        return self.route(0, h, inputs)

    def readout(self, x: Tensor, targets: Tensor, inner: Tensor | None = None, prefix_id: Tensor | None = None) -> Tensor:
        logits = self.head(x)
        if prefix_id is not None:
            logits = logits + self.memory.logits(inner, prefix_id)
        logits = softcap(logits.float())
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none", ignore_index=-100).view_as(targets)

    def stage_slots(self, s: int, length: int) -> int:
        """The guard of stage ``s`` in a row of ``length`` bytes. It comes from the
        row and not from the outer stage's capacity, which depends on which rows
        share a microbatch and so must not change a decision."""
        for _ in range(s + 1):
            length = chunk_slots(length, self.config.max_chunk_fraction)
        return length

    def select_ends(self, s: int, p: Tensor, live: Tensor | None, row_length: int) -> tuple[Tensor, Tensor, int]:
        """(ends, natural, capacity). The one host sync per stage: the capacity
        decides the next stage's static length, and never a decision. ``live``
        masks an inner stage's padding; every byte of a row is real, including
        unscored context, so the byte stage has none."""
        natural = p > 0.5
        if live is not None:
            natural = natural & live
        limit = self.stage_slots(s, row_length)
        ends = natural & (natural.long().cumsum(1) <= limit)
        count = int(ends.sum(1).max().item())
        capacity = next(c for c in capacity_grid(limit) if c >= max(count, 1))
        return ends, natural, capacity

    def select_chunks(self, s: int, h: Tensor, p: Tensor, valid: Tensor, inputs: Tensor) -> tuple[Tensor, Tensor, int, Chunks, Tensor]:
        """(ends, natural, capacity, layout, each slot's vector for the next stage)."""
        ends, natural, capacity = self.select_ends(s, p, valid if s else None, inputs.size(1))
        chunks = chunks_from_ends(ends, capacity, self.config.alignment)
        stage = self.stages[s]
        selected = pool_chunks(h, ends, chunks, "end" if stage.pool is not None else self.config.pool, self.config.alignment)
        if stage.pool is not None:
            selected = selected + self.part(("pool", s), inputs.size(1) * capacity, stage.pool)(h, ends, chunks.route, chunks.valid)
        memory = None
        if self.memory is not None and s == 0 and self.memory.keys is not None:
            if self.training:
                self.memory.keys.update(h)
            rows = self.part(("memory_keys",), inputs.size(1), self.memory.keys)(h)
            chunks.prefix_id = torch.where(ends, 0, rows)
            memory = self.part(("chunk_memory",), capacity, self.memory.read_chunk)(torch.gather(rows, 1, chunks.end_index))
        elif self.memory is not None and s == 0:
            strings = block_prefix_hash(inputs, ends, self.powers_for(inputs.size(1), inputs.device))
            chunks.prefix_id = torch.where(ends, 0, hash_bucket(strings, self.memory.bits))
            completed = hash_bucket(torch.gather(strings, 1, chunks.end_index), self.memory.bits)
            memory = self.part(("chunk_memory",), capacity, self.memory.read_chunk)(completed)
        if stage.lift is not None:
            selected = self.part(("lift", s), capacity, stage.lift)(selected, memory)
        elif stage.pad is not None:
            selected = torch.cat([selected, stage.pad.type_as(selected).expand(*selected.shape[:2], -1)], -1)
        return ends, natural, capacity, chunks, selected

    @torch.no_grad()
    def plan_step(self, inputs: Tensor, targets: Tensor, microbatch: int) -> tuple[Tensor, list]:
        """(row order, each ordered microbatch's ``step_rates``), without the main
        network.

        A microbatch's main network runs at the length of its busiest row, and
        rows differ a lot: mixing them pads about 1.6 slots per chunk. In order of
        chunk count they pad about 1.1. Only the ratio loss depended on which rows
        share a microbatch, and `BatchRate` keeps it what it was: a row's batch is
        the one it was dealt to. ``row`` scope has no batch to keep."""
        S = len(self.stages)
        T = inputs.size(1)
        if self.surprise_seen:
            return self.plan_from_last_step(inputs, microbatch)
        rates: list[list[Tensor]] = [[] for _ in range(S)]
        levels: list[list[Tensor]] = [[] for _ in range(S)]
        counts = []
        for start in range(0, inputs.size(0), microbatch):
            rows = slice(start, start + microbatch)
            valid = targets[rows] >= 0
            x = self.part(("embed",), T, self.embed)(inputs[rows])
            for s, stage in enumerate(self.stages):
                # The last stage's state only serves its router; with a stack of its
                # own, the router does not need it.
                h = None if s + 1 == S and stage.router_encoder is not None else self.encode(s, x)
                p = self.route(s, h, inputs[rows])
                hard = (p > 0.5) & valid
                if isinstance(stage.router, SurpriseRouter):
                    levels[s].append(self.part(("router_level", s), T, stage.router.level)(h, inputs[rows])[valid])
                elif isinstance(stage.router, EntropyRouter):
                    levels[s].append(self.part(("router_level", s), T, stage.router.level)(h)[valid])
                elif stage.router.threshold is not None:
                    levels[s].append(torch.logit(p[valid], eps=1e-6) + stage.router.threshold)
                elements = valid.sum().clamp(min=1).float()
                rates[s].append(torch.stack((hard.sum() / elements, torch.where(valid, p, 0).sum().float() / elements, elements)))
                if s + 1 == S:
                    counts.append(hard.sum(1))
                else:
                    *_, chunks, x = self.select_chunks(s, h, p, valid, inputs[rows])
                    valid = chunks.valid
        # This batch's rate is the budget exactly. The next evaluation reads the
        # level the last batch left, so what it decides depends on no other row.
        for stage, logits in zip(self.stages, levels):
            if logits and isinstance(stage.router, SurpriseRouter):
                stage.router.calibrate(torch.cat(logits))
            elif logits:
                stage.router.threshold.copy_(torch.quantile(torch.cat(logits), 1 - 1 / stage.config.target))
        order = torch.cat(counts).argsort(stable=True)
        groups = order.split(microbatch)
        if self.config.ratio_scope != "batch":
            return order, [None] * len(groups)
        by_row = [torch.stack(stage).repeat_interleave(microbatch, 0) for stage in rates]
        return order, [tuple(BatchRate(*stage[rows].unbind(1)) for stage in by_row) for rows in groups]

    def run_stage(
        self, s: int, x: Tensor, valid: Tensor, inputs: Tensor, ablate: bool, boundaries, step_rates
    ) -> tuple[Tensor, Tensor, tuple]:
        """(stage output, summed ratio loss of this and inner stages, what the
        readout needs beyond the output). ``valid`` marks the elements the ratio
        loss and telemetry count."""
        stage = self.stages[s]
        L = x.size(1)
        h = self.encode(s, x)
        if isinstance(stage.router, SurpriseRouter):
            level = self.part(("router_level", s), L, stage.router.level)(h, inputs)
            p = self.part(("router", s), L, stage.router)(level)
            if self.training:
                self.surprise_seen.append((inputs, p > 0.5, level[valid].detach()))
        else:
            p = self.route(s, h, inputs)
        step = None if step_rates is None else step_rates[s]
        if isinstance(stage.router, ModelSurpriseRouter):
            rate = p.new_zeros(())  # `forward` adds its fit, once the row's loss exists
            self.surprise_state = h
        elif isinstance(stage.router, EntropyRouter):
            rate = self.part(("router_loss", s), L, stage.router.loss)(h, inputs, valid)
        else:
            rate = ratio_loss(p, valid, stage.config.target, self.config.ratio_form, self.config.ratio_scope, step)
        if boundaries is not None and s == 0:
            p = boundaries(p)
        ends, natural, capacity, chunks, selected = self.select_chunks(s, h, p, valid, inputs)
        if s + 1 < len(self.stages):
            z, inner_rate, _ = self.run_stage(s + 1, selected, chunks.valid, inputs, ablate, boundaries, step_rates)
            rate = rate + inner_rate
        else:
            mask = self.mask_for(self.main, capacity, x.device)
            z = self.part(("main",), capacity, self.main)(selected, mask)
        if stage.lift is None:
            z = z[..., : stage.config.dim]
        if ablate:
            z = torch.zeros_like(z)
        weight = torch.gather(p, 1, chunks.end_index)
        c = torch.where(ends, p, 1 - p)
        merged = self.part(("merge", s), L * capacity, stage.merge)(z, weight, chunks.route, c, h)
        mask = self.mask_for(stage.decoder, L, x.device)
        decoder = self.part(("decoder", s), L, stage.decoder)
        readout = ()
        if stage.lift is None:
            out = decoder(merged, mask)
        elif chunks.prefix_id is None:
            out = decoder(h, mask, merged)
        else:
            out = decoder(h + self.part(("prefix_memory",), L, self.memory.read_prefix)(chunks.prefix_id).type_as(h), mask, merged)
            readout = (merged, chunks.prefix_id)
        self.last_trace.insert(0, StageTrace(p.detach(), ends, natural, valid, capacity, L, chunks))
        return out, rate, readout

    @torch.no_grad()
    def plan_from_last_step(self, inputs: Tensor, microbatch: int) -> tuple[Tensor, list]:
        """A surprise router's plan with no encoder pass. Nothing it trains on depends on
        this batch's rate, so the budget can be the last step's, and the rows' order, which
        only saves padding, can come from what each byte tended to do. A row's cuts are
        mostly a function of its bytes (R^2 of .8-.9 on the last byte alone)."""
        router = self.stages[0].router
        seen, ends, values = zip(*self.surprise_seen)
        self.surprise_seen = []
        bytes_, fired = torch.cat(seen).flatten(), torch.cat(ends).flatten().float()
        router.calibrate(torch.cat(values), fired.mean())
        total = fired.new_zeros(BYTE_VOCAB).scatter_add(0, bytes_, fired)
        count = fired.new_zeros(BYTE_VOCAB).scatter_add(0, bytes_, torch.ones_like(fired))
        router.byte_rate.copy_(total / count.clamp(min=1))
        order = router.byte_rate[inputs].sum(1).argsort(stable=True)
        return order, [None] * math.ceil(inputs.size(0) / microbatch)

    def forward(
        self, inputs: Tensor, targets: Tensor, ablate_global: bool = False, boundaries=None, step_rates=None
    ) -> tuple[Tensor, Tensor]:
        """(per-position NLL in nats, per-position ratio loss).

        ``ablate_global`` zeroes the first inner output: a knock-out the
        decoder never trained with, an upper bound on what the inner stages
        contribute. ``boundaries`` (diagnostic) replaces the byte stage's
        ``p``, which sets both its decisions and its EMA weights, to test where
        the router puts them. ``step_rates`` comes from `plan_step`.
        """
        self.last_trace = []
        T = inputs.size(1)
        valid = targets >= 0
        x = self.part(("embed",), T, self.embed)(inputs)
        out, rate, readout = self.run_stage(0, x, valid, inputs, ablate_global, boundaries, step_rates)
        nll = self.part(("readout",), T, self.readout)(out, targets, *readout)
        self.last_stats = self.stats(rate) if self.collect_stats else {}
        if self.surprise_state is not None:
            h, self.surprise_state = self.surprise_state, None
            rate = rate + self.part(("router_loss", 0), T, self.stages[0].router.loss)(h, inputs, nll, valid)
            if self.collect_stats:
                self.last_stats |= self.surprise_stats(h, inputs, nll, valid)
        return nll, rate * valid

    @torch.no_grad()
    def surprise_stats(self, h: Tensor, inputs: Tensor, nll: Tensor, valid: Tensor) -> dict[str, Tensor]:
        """How well the head reads the network's loss, and the budget it spends."""
        router = self.stages[0].router
        with torch.autocast(h.device.type, enabled=False):
            have = router.level(h[:, 1:], inputs[:, 1:])[valid[:, :-1]].double()
            want = nll[:, :-1].detach()[valid[:, :-1]].double()
            a, b = have - have.mean(), want - want.mean()
            corr = (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt().clamp(min=1e-12)
        return {"s0_surprise_corr": corr.float(), "s0_surprise_budget": router.threshold, "s0_surprise_mean": want.mean().float()}

    @torch.no_grad()
    def stats(self, rate: Tensor) -> dict[str, Tensor]:
        """Masked sums only: boolean indexing or a Python branch on a tensor
        would add a host sync to every microbatch."""
        stats: dict[str, Tensor] = {"ratio_loss": rate.detach()}
        executed = 1.0
        flops = 0.0
        for s, trace in enumerate(self.last_trace):
            p = trace.p
            n = trace.valid.sum().clamp(min=1)
            hard = (p > 0.5) & trace.valid
            rest = ~hard & trace.valid
            flops += executed * (self.flop_costs[f"stage{s}"] + self.slot_flop_costs[f"stage{s}"] * trace.length)
            executed = executed * trace.capacity / trace.length
            stats |= {
                # Of the whole row: the engine averages microbatches, and a mean
                # of these is the step's rate where a mean of its inverse is not.
                f"s{s}_chunks_per_byte": (trace.ends & trace.valid).sum() / self.last_trace[0].valid.sum().clamp(min=1),
                f"s{s}_router_rate": hard.sum() / n,
                f"s{s}_mean_p": torch.where(trace.valid, p, 0).sum() / n,
                f"s{s}_mean_p_end": torch.where(hard, p, 0).sum() / hard.sum().clamp(min=1),
                f"s{s}_mean_p_rest": torch.where(rest, p, 0).sum() / rest.sum().clamp(min=1),
                f"s{s}_dropped_end_fraction": (trace.natural & ~trace.ends).sum() / trace.natural.sum().clamp(min=1),
                f"s{s}_capacity": p.new_tensor(float(trace.capacity)),
            }
        main = self.flop_costs["main"] + self.slot_flop_costs["main"] * self.last_trace[-1].capacity
        stats["flops_per_byte"] = p.new_tensor(float(flops + executed * main))
        if self.memory is not None and self.memory.keys is not None:
            ids = self.last_trace[0].chunks.prefix_id
            stats["memory_rows_read"] = p.new_tensor(float(torch.unique(ids).numel()))
        return stats

    @cached_property
    def flop_costs(self) -> dict[str, float]:
        """Training matmul FLOPs (6 x weights touched) per element of each
        stack, window attention scores included; KDA's recurrence is folded into
        its projections, as in `pretraining.hbyte.model.flops_per_atom`."""

        def stack_cost(stack: Isotropic) -> float:
            windowed = sum(
                12 * block.attn.head_dim * block.attn.num_heads * stack.window
                for block in stack.blocks
                if isinstance(block.attn, LocalAttention)
            )
            return 6 * sum(p.numel() for p in stack.parameters() if p.ndim == 2) + windowed

        costs = {}
        for s, stage in enumerate(self.stages):
            own = sum(p.numel() for m in (stage.router, stage.merge, stage.pool) if m is not None for p in m.parameters() if p.ndim == 2)
            costs[f"stage{s}"] = stack_cost(stage.encoder) + stack_cost(stage.decoder) + 6 * own
            if stage.router_encoder is not None:
                costs[f"stage{s}"] += stack_cost(stage.router_encoder)
        costs["stage0"] += 6 * self.head.weight.numel()
        costs["main"] = stack_cost(self.main)
        # A lift runs once per slot of the stage it feeds.
        keys = [f"stage{s}" for s in range(1, len(self.stages))] + ["main"]
        for key, stage in zip(keys, self.stages):
            if stage.lift is not None:
                costs[key] += 6 * stage.lift.proj.weight.numel()
        if self.memory is not None:
            costs["stage0"] += 6 * self.memory.prefix_head.weight.numel()
            if self.memory.keys is not None:  # forward only, and no parameters to count it
                costs["stage0"] += 2 * self.memory.keys.codebook.numel()
        return costs

    @cached_property
    def slot_flop_costs(self) -> dict[str, float]:
        """Global attention's FLOPs per element per element of its stage's length."""

        def stack_cost(stack: Isotropic) -> float:
            return sum(
                6 * block.attn.head_dim * block.attn.num_heads
                for block in stack.blocks
                if isinstance(block.attn, CausalSelfAttention)
            )

        costs = {f"stage{s}": stack_cost(stage.encoder) + stack_cost(stage.decoder) for s, stage in enumerate(self.stages)}
        costs["main"] = stack_cost(self.main)
        return costs


def build_model(config: HNetConfig) -> HNet:
    return HNet(config)


@torch.no_grad()
def initialize(model: HNet, seed: int) -> None:
    torch.manual_seed(seed)
    poison_parameters(model)
    initialize_blocks(model)
    model.byte_embed.weight.normal_()
    if model.ngram_embed is not None:
        model.ngram_embed.weight.normal_()
    zero_init(model.head)
    for stage in model.stages:
        stage.router.reset()
        if stage.pool is not None:
            zero_init(stage.pool.score)
            zero_init(stage.pool.value)
        if stage.lift is None:
            # Upstream keeps this bias at nn.Linear's default; only the weight is
            # zeroed, and that was the part the paper found to matter.
            stage.merge.residual.weight.zero_()
            bound = 1 / stage.merge.residual.bias.numel() ** 0.5
            stage.merge.residual.bias.uniform_(-bound, bound)
        else:
            normal_init(stage.lift.proj.weight)
            # The first injection is live and the rest start at zero, like any
            # residual branch.
            normal_init(stage.decoder.inject[0].weight)
            for inject in stage.decoder.inject[1:]:
                zero_init(inject)
        if stage.merge.start is not None:
            stage.merge.start.zero_()
        if stage.pad is not None:
            stage.pad.zero_()
    if model.memory is not None:
        model.memory.chunk_gain.zero_()
        model.memory.prefix_gain.zero_()
        zero_init(model.memory.prefix_head)
        # The modulator starts at one: an unseen prefix reads the plain state.
        model.memory.prefix_out.weight.fill_(1)
        model.memory.chunk_embed.weight.normal_()
        model.memory.prefix_embed.weight.normal_()
    require_initialized(model)


def lookup_tables(model: HNet) -> list[nn.Parameter]:
    tables = [model.byte_embed.weight]
    if model.ngram_embed is not None:
        tables.append(model.ngram_embed.weight)
    if model.memory is not None:
        tables += [model.memory.chunk_embed.weight, model.memory.prefix_embed.weight, model.memory.prefix_out.weight]
    return tables


def direct_outputs(model: HNet) -> list[nn.Parameter]:
    """Matrices with no Muon-appropriate shape meaning: the byte head and the
    routers, whose decisions are per-position, as in hbyte's learned router."""
    outputs = [model.head.weight]
    if model.memory is not None:
        outputs.append(model.memory.prefix_head.weight)
    for stage in model.stages:
        outputs += [p for p in stage.router.parameters() if p.ndim == 2]
    return outputs


def parameter_report(model: HNet) -> dict[str, int]:
    tables = {id(p) for p in lookup_tables(model)}
    total = sum(p.numel() for p in model.parameters())
    lookup = sum(p.numel() for p in model.parameters() if id(p) in tables)
    report = {"total": total, "lookup": lookup, "compute": total - lookup, "main": sum(p.numel() for p in model.main.parameters())}
    for s, stage in enumerate(model.stages):
        report[f"stage{s}"] = sum(p.numel() for p in stage.parameters())
    return report


def flops_per_byte(model: HNet) -> dict[str, float]:
    """Nominal training FLOPs per byte at the configured targets. The realized
    figure is logged as ``flops_per_byte`` from the executed slots."""
    report: dict[str, float] = {}
    rate = 1.0
    length = float(model.config.seq_len)
    for s, stage in enumerate(model.stages):
        report[f"stage{s}"] = rate * (model.flop_costs[f"stage{s}"] + model.slot_flop_costs[f"stage{s}"] * length)
        rate /= stage.config.target
        length /= stage.config.target
    report["main"] = rate * (model.flop_costs["main"] + model.slot_flop_costs["main"] * length)
    return report
