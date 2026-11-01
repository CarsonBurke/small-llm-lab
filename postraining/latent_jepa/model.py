"""Latent JEPA reasoner: a MotionJEPA-style latent model over text, its detached
decoder, and a matched token-LM control.

One latent per token. The encoder E maps token t's local window (tokens
t-w+1..t, ``encoder_window`` w) to the latent e_t, the text "frame". It is
local on purpose: a contextual encoder reading the prompt as tokens could
compute the answer itself and hand it to the predictor, so the latent stream
would not be where the reasoning happens. ``encoder_window = 0`` is the
contextual (full causal) arm, meant to run with ``target_detach``.

The predictor P is a causal transformer over latents only (in a latent-only LM
the latent is the action, so there is no action conditioning). It regresses
the next latent directly: the traces are deterministic given the prompt, so
pretraining has no noise model. Exploration noise is an RL choice, z = mu +
s * eps with an explicit per-dimension scale s (SIGReg keeps latents near
N(0, I), so s is a fraction of the latent scale). Loss, after MotionJEPA:

- pred: MSE(mu_t, e_{t+1}), targets not detached (unless ``target_detach``);
- inverse: CE of token_{t+1} from (e_t, e_{t+1}). For text the change
  between consecutive frames is exactly one discrete token. With a windowed
  encoder e_{t+1} already contains token_{t+1}, so this is a token-identity
  anchor (anti-collapse toward readable geometry), not MotionJEPA's
  dynamics-bearing inverse regression. An MLP head reads tokens off clusters
  at any separation, so its CE reaches zero with digit centroids far closer
  than the within-digit spread and then stops shaping the latent. ``anchor
  = "prototype"`` replaces it with learned per-token prototypes c_v scoring
  every latent as a unit-variance Gaussian around its token's prototype,
  logits_v = -||e_t - c_v||^2 / 2. That is a linear softmax whose bias is
  tied to the prototype norm and whose temperature is SIGReg's latent unit:
  token identity must be linearly readable at that scale, so the prediction
  MSE prices a wrong token. It does not make tight clusters (measured digit
  separation stays below 1) and it still saturates; the prototypes double
  as the decoder (``PrototypeDecoder``). ``anchor_noise`` s scores e + s *
  eps instead, so the CE stays unsaturated until each token's margin exceeds
  the noise in latent units;
- predictive anchor (``predictive_anchor_weight`` > 0): the prototype CE of
  token_{t+1} from mu_t (every pass, frozen prototypes). It prices a wrong
  next token in the predictor as sharply as a token LM's CE does, routed
  through the latent the decoder reads;
- sigreg: SIGReg(e), per position across the batch, or (``sigreg_flat``) over
  every valid latent flattened into one population, MotionJEPA's
  ``lewm-sigreg-flattened``. With a fixed prompt layout some positions hold
  the same window in every row, which per-position SIGReg cannot spread;
- span (``span_weight`` > 0): DISReg over text. The change between two
  latents e_t and e_{t+K} is the K tokens appended in between, so a separate
  span encoder D embeds those raw tokens, SIGReg (flat) shapes the span
  embeddings, and a predictor from (e_t, e_{t+K}, K) regresses them (MSE,
  both sides attached, as DISReg). K is drawn from 1, 2, 4, ... span_max.
  Where both ends are written numbers, predicting the span's content from
  the endpoints favours latents in which value differences are easy to
  read, which is the geometry hypothesis under test.

Exposure: at inference P consumes its own predictions. Pretraining runs
``self_feed_passes`` extra predictor passes in which a ``self_feed_fraction``
of input latents are replaced by the previous pass's detached prediction
sg(mu), so prediction errors chain over up to ``self_feed_passes`` steps. Fed
passes score against detached targets, so corrupted histories train the
predictor but never shape the encoder.

Latent noise (``latent_noise`` s > 0): in training every predictor input is
e + s * eps, the RL actor's exploration noise, against clean targets. SIGReg
fixes the latent scale, so the encoder cannot outgrow the noise: tokens whose
futures differ must sit more than s apart, and confusing tokens with similar
futures costs little, so the metric of the latent is left to the dynamics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .decode import StaticKV
from .linear_ce import linear_cross_entropy
from .linear_ce import reference as linear_ce_reference
from .lookup import lookup_backward
from .sketch import reference_sketch, sketch
from .task import END_THINK, EOS, PAD, SumTask


@dataclass(frozen=True)
class LatentConfig:
    vocab: int = 256
    pad_id: int = PAD  # the SumTask PAD; byte corpora use vocab.PAD
    max_len: int = 128
    dim: int = 128
    heads: int = 4
    encoder_window: int = 3
    encoder_layers: int = 2
    predictor_layers: int = 4
    latent_dim: int = 64
    projector_hidden: int = 512
    inverse_hidden: int = 512
    target_detach: bool = False
    # MotionJEPA weights (pred weight 1).
    inverse_weight: float = 0.5
    anchor: str = "inverse"
    sigreg_weight: float = 0.25
    sigreg_projections: int = 1024
    sigreg_knots: int = 17
    sigreg_positions: int = 32
    sigreg_flat: bool = False
    # DISReg over spans (MotionJEPA weights: difference SIGReg 2.0, prediction 0.5).
    span_weight: float = 0.0
    span_sigreg_weight: float = 2.0
    span_max: int = 16
    span_pairs: int = 8
    span_layers: int = 1
    self_feed_passes: int = 2
    self_feed_fraction: float = 0.5
    latent_noise: float = 0.0
    # Prototype anchor only: score e + anchor_noise * eps (training), and add
    # the prototype CE of token_{t+1} from the predicted mu_t.
    anchor_noise: float = 0.0
    predictive_anchor_weight: float = 0.0

    def __post_init__(self):
        if (self.encoder_window < 0 or self.self_feed_passes < 0 or not 0 <= self.self_feed_fraction <= 1
                or self.latent_noise < 0):
            raise ValueError("invalid latent config")
        if self.encoder_window == 0 and not self.target_detach:
            raise ValueError("the contextual encoder arm runs with target_detach")
        if not 0 <= self.pad_id < self.vocab:
            raise ValueError("pad_id must be a vocabulary id")
        if self.anchor not in ("inverse", "prototype"):
            raise ValueError("anchor must be inverse or prototype")
        if self.anchor_noise < 0 or self.predictive_anchor_weight < 0:
            raise ValueError("anchor noise and predictive anchor weight are non-negative")
        if (self.anchor_noise or self.predictive_anchor_weight) and self.anchor != "prototype":
            raise ValueError("anchor noise and the predictive anchor need the prototype anchor")
        if self.span_weight < 0 or self.span_max < 1 or self.span_max & (self.span_max - 1) or self.span_pairs < 1:
            raise ValueError("span DISReg needs a non-negative weight, a power-of-two span_max and pairs")

    @property
    def span_lengths(self) -> tuple[int, ...]:
        return tuple(2 ** i for i in range(self.span_max.bit_length()))


class _Lookup(torch.autograd.Function):
    """Rows of ``weight`` at ``index``, with a deterministic weight gradient
    that is not an indexed accumulation. Deterministic indexed accumulation
    sorts the indices and adds each row's duplicates serially, which for a
    byte-sized table read tens of thousands of times per step was a third of
    the step. On CUDA the gradient is ``lookup.py``'s kernel (fp32 sums over
    the sorted staircase, O(N D)); elsewhere the dense one-hot product.
    Both equal the fp32 sum up to summation order."""

    @staticmethod
    def forward(ctx, weight: Tensor, index: Tensor) -> Tensor:
        ctx.save_for_backward(index)
        ctx.rows = weight.shape[0]
        return F.embedding(index, weight)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (index,) = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1]).float()
        if g.is_cuda:
            return lookup_backward(index.reshape(-1), g, ctx.rows), None
        hot = F.one_hot(index.reshape(-1), ctx.rows).to(g.dtype)
        return hot.T @ g, None


class Embedding(nn.Embedding):
    """``nn.Embedding`` (same parameters and forward) whose weight gradient is
    ``_Lookup``'s."""

    def forward(self, index: Tensor) -> Tensor:
        return _Lookup.apply(self.weight, index)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.reads_after: slice | None = None  # ``add_thought_gate``'s thought columns, set per layout

    def add_thought_gate(self, period: int | None = None) -> None:
        """Queries after the thoughts attend the other keys as if the thoughts were absent, plus a gated
        attention of their own over the thoughts: G(q) = w q + b per head, zero, so this starts as K=0.
        ``period``: thoughts come in blocks of this many slots, and a query reads earlier blocks only through
        the gate, its own block directly. None is one block, every thought."""
        self.gate_period = period
        d = self.qkv.in_features // self.heads
        self.gate_w = nn.Parameter(torch.zeros(self.heads, d))
        self.gate_b = nn.Parameter(torch.zeros(self.heads))

    def gated_step(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, earlier: Tensor) -> Tensor:
        """``gated_attention`` of one query on a captured graph: ``earlier`` (keys,) is the decoder's buffer of the
        query's earlier blocks, set before each replay, so one graph serves every prompt length and any closed read."""
        reads = mask & earlier
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask & ~earlier)
        seen = reads.any(-1, keepdim=True)
        thoughts = seen * F.scaled_dot_product_attention(q, k, v, attn_mask=reads | ~seen)
        g = (q * self.gate_w[None, :, None]).sum(-1, keepdim=True) + self.gate_b[None, :, None, None]
        return out + g * thoughts

    def gated_attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, past: int) -> Tensor:
        cols, t = self.reads_after, q.shape[2]
        period = self.gate_period or cols.stop - cols.start
        first = max(cols.start + period - past, 0)  # the first query with an earlier block
        if first >= t:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        full = mask.expand(q.shape[0], q.shape[1], t, k.shape[2])
        # Each query's earlier blocks: thought columns below the start of its own block.
        keys, queries = torch.arange(k.shape[2], device=q.device), past + torch.arange(t, device=q.device)
        ends = (cols.start + (queries - cols.start).div(period, rounding_mode="floor") * period).clamp(max=cols.stop)
        earlier = (keys >= cols.start) & (keys[None] < ends[:, None])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=full & ~earlier)
        after = q[:, :, first:]
        reads = (full & earlier)[:, :, first:, cols.start:cols.stop]  # a diagnostic's hidden thoughts, and padded queries: none
        seen = reads.any(-1, keepdim=True)
        thoughts = seen * F.scaled_dot_product_attention(after, k[:, :, cols.start:cols.stop], v[:, :, cols.start:cols.stop],
                                                         attn_mask=reads | ~seen)
        g = (after * self.gate_w[None, :, None]).sum(-1, keepdim=True) + self.gate_b[None, :, None, None]
        return torch.cat([out[:, :, :first], out[:, :, first:] + g * thoughts], 2)

    def forward(self, x: Tensor, cache: dict | None = None, causal: bool = True, mask: Tensor | None = None,
                last: bool = False) -> Tensor:
        """``mask`` (B, 1, T, keys) bool, True = attend, replaces the causal
        rule (segment-packed rows, left-padded rollouts). ``last``: only the
        final position's output (a bidirectional encoder window's readout)."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if last:
            if causal or cache is not None or mask is not None:
                raise ValueError("last-position output is for bidirectional encoder windows")
            q, x, t = q[:, :, -1:], x[:, -1:], 1
        if isinstance(cache, StaticKV):
            k, v = cache.append(k, v)
        elif cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        past = k.shape[2] - t
        if isinstance(cache, StaticKV) and hasattr(self, "gate_w") and cache.owner_ref().stepping:
            out = self.gated_step(q, k, v, mask, cache.owner_ref().earlier[:k.shape[2]])
        elif self.reads_after is not None:
            out = self.gated_attention(q, k, v, mask, past)
        elif mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        elif not causal:
            # Encoder windows: very many tiny sequences (beyond SDPA's launch
            # grid), so plain attention.
            att = (q @ k.transpose(-1, -2)) * (d // self.heads) ** -0.5
            out = att.softmax(-1) @ v
        elif t == 1:
            # One new query sees every cached key.
            out = F.scaled_dot_product_attention(q, k, v)
        elif past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(past)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(out.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, dim: int, heads: int, layers: int, max_len: int, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.pos = nn.Parameter(torch.randn(max_len, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, start: int = 0, caches: list[dict] | None = None, positions: Tensor | None = None,
                mask: Tensor | None = None) -> Tensor:
        """Positions ``start``.. for every row, or per-token ``positions``
        (B, T) (segments restart at 0)."""
        x = x + (self.pos[start : start + x.shape[1]] if positions is None else _Lookup.apply(self.pos, positions))
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i], self.causal, mask)
        return self.norm(x)

    def add_thought_rows(self, slots: int, near: tuple[int, int] | None = None) -> None:
        """One table row per thinking slot past the text's ``max_len``. Each starts as a copy of a text
        row, spread evenly over the trained curve without its end rows (row 0 and the row the layout clamps
        to are outliers), so neighbouring thoughts differ about as neighbouring text positions do.

        ``near`` (start, shared): each instead starts at the row it would share among ``shared`` rows from
        ``start``, the shared layout at a typical prompt, with the fresh rows' own noise to tell them apart."""
        rows = self.pos.shape[0]
        if not 1 <= slots <= rows - 2:
            raise ValueError("thought rows are spread over distinct rows of the text table")
        if near is None:
            picks = torch.linspace(1, rows - 2, slots, device=self.pos.device).round().long()
            added = self.pos.data[picks]
        else:
            start, shared = near
            if not (shared >= 1 and 0 <= start and start + shared <= rows):
                raise ValueError("the shared rows lie in the text table")
            picks = start + torch.arange(slots, device=self.pos.device) * shared // slots
            generator = torch.Generator(device=self.pos.device).manual_seed(0)
            added = self.pos.data[picks] + .02 * torch.randn(slots, self.pos.shape[1], device=self.pos.device,
                                                             dtype=self.pos.dtype, generator=generator)
        self.pos = nn.Parameter(torch.cat([self.pos.data, added]), requires_grad=self.pos.requires_grad)

    def add_draft_rows(self, start: int, offsets: Tensor, period: int) -> None:
        """One table row per draft slot past the text's ``max_len``, a copy of text row ``start`` + its block offset,
        where the zero-slot answer sits at a typical prompt. The first block's are exact; each later block's carry
        fresh noise of the table's own scale, to tell the blocks apart."""
        slots = offsets.shape[0]
        added = self.pos.data[start + offsets]
        generator = torch.Generator(device=self.pos.device).manual_seed(0)
        noise = .02 * torch.randn(slots, self.pos.shape[1], device=self.pos.device, dtype=self.pos.dtype, generator=generator)
        noise[:period] = 0
        self.pos = nn.Parameter(torch.cat([self.pos.data, added + noise]), requires_grad=self.pos.requires_grad)

    def read_after(self, cols: slice | None) -> None:
        for block in self.blocks:
            block.reads_after = cols

    def last(self, x: Tensor) -> Tensor:
        """(N, w, dim) bidirectional windows -> (N, dim), the last position's
        output: as ``forward(x)[:, -1]``, without the final block's other
        queries."""
        if self.causal:
            raise ValueError("last-position output is for bidirectional encoder windows")
        x = x + self.pos[: x.shape[1]]
        for i, block in enumerate(self.blocks):
            x = block(x, None, False, None, last=i == len(self.blocks) - 1)
        return self.norm(x)[:, 0]


def segment_layout(segments: Tensor) -> tuple[Tensor, Tensor]:
    """(positions (B, T), attention mask (B, 1, T, T)) for rows packed with
    several segments (non-decreasing ids per row): positions restart at 0 at
    each segment and a token attends causally within its own segment only."""
    b, t = segments.shape
    index = torch.arange(t, device=segments.device).expand(b, t)
    starts = torch.ones_like(segments, dtype=torch.bool)
    starts[:, 1:] = segments[:, 1:] != segments[:, :-1]
    positions = index - torch.where(starts, index, torch.zeros_like(index)).cummax(1).values
    causal = torch.ones(t, t, dtype=torch.bool, device=segments.device).tril()
    mask = (segments[:, :, None] == segments[:, None, :]) & causal
    return positions, mask[:, None]


def padded_mask(key_valid: Tensor) -> Tensor:
    """(B, 1, T, T) attention mask of left-padded rows whose real positions
    are ``key_valid`` (B, T): causal over real keys; a padded query attends
    to itself only."""
    width = key_valid.shape[1]
    causal = torch.ones(width, width, dtype=torch.bool, device=key_valid.device).tril()
    eye = torch.eye(width, dtype=torch.bool, device=key_valid.device)
    return ((causal & key_valid[:, None, :]) | eye)[:, None]


def compress_thought_positions(positions: Tensor, cols: slice, position_slots: int) -> Tensor:
    """(B, T) uncapped ``positions`` with the K thinking slots at ``cols``
    sharing ``position_slots`` positions in order, and every later column
    moved back by the difference: a row's forced tail and answer sit at the
    positions they hold with ``position_slots`` slots, inside the window the
    table was trained on, however long the row thinks."""
    k = cols.stop - cols.start
    slot = torch.arange(k, device=positions.device)
    shift = torch.zeros(positions.shape[1], dtype=positions.dtype, device=positions.device)
    shift[cols.start:cols.stop] = slot - slot * position_slots // k
    shift[cols.stop:] = k - position_slots
    return positions - shift


def own_thought_positions(positions: Tensor, cols: slice, max_len: int) -> Tensor:
    """(B, T) layout with slot s at its own row, ``max_len`` + s (``Transformer.add_thought_rows``), the
    same row in every row of the batch. Text keeps the positions it was given."""
    k = cols.stop - cols.start
    positions = positions.clone()
    positions[:, cols] = max_len + torch.arange(k, device=positions.device)
    return positions


def workspace_positions(positions: Tensor, cols: slice, window: int) -> Tensor:
    """(B, T) uncapped ``positions`` of a fixed workspace: slot s holds the s mod ``window``th of the
    ``window`` positions, so any ``window`` consecutive slots hold distinct ones, and later columns sit
    where a ``window``-slot run holds them."""
    k = cols.stop - cols.start
    slot = torch.arange(k, device=positions.device)
    shift = torch.zeros(positions.shape[1], dtype=positions.dtype, device=positions.device)
    shift[cols.start:cols.stop] = slot - slot % window
    shift[cols.stop:] = k - window
    return positions - shift


def workspace_keep(width: int, cols: slice, window: int, device) -> Tensor:
    """(T, T) bool: which keys a query may read under a fixed workspace. Each thought reads the prompt
    and the last ``window`` thoughts, itself included; every later query the prompt and the final
    ``window`` thoughts, whatever the thought count."""
    keep = torch.ones(width, width, dtype=torch.bool, device=device)
    keep[cols.start:, cols] = False
    for t in range(cols.start, cols.stop):
        keep[t, max(cols.start, t - window + 1):t + 1] = True
    keep[cols.stop:, cols.stop - window:cols.stop] = True
    return keep


def padded_layout(key_valid: Tensor, max_len: int) -> tuple[Tensor, Tensor]:
    """(positions (B, T), attention mask) of left-padded rows: positions
    count real keys from 0 (capped at the window's last position; only
    padding past a row's end reaches the cap). A rollout's cached steps see
    exactly this, so a full forward over [prompt, completion] reproduces
    them."""
    positions = (key_valid.long().cumsum(1) - 1).clamp(min=0, max=max_len - 1)
    return positions, padded_mask(key_valid)


class MaskedBatchNorm(nn.Module):
    """BatchNorm1d over the last dim whose batch statistics use valid rows
    only (static shapes, so it compiles); eval uses running statistics.
    ``track=False`` normalizes with batch statistics without folding them
    into the running ones."""

    def __init__(self, features: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))

    def forward(self, x: Tensor, valid: Tensor | None = None, track: bool = True) -> Tensor:
        if self.training:
            flat = x.reshape(-1, x.shape[-1]).float()
            w = torch.ones(flat.shape[0], 1, device=x.device) if valid is None else \
                valid.reshape(-1, 1).float()
            n = w.sum()
            mean = (flat * w).sum(0) / n
            var = ((flat - mean).square() * w).sum(0) / n
            if track:
                with torch.no_grad():
                    self.running_mean.lerp_(mean, self.momentum)
                    self.running_var.lerp_(var * n / (n - 1).clamp(min=1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        out = (x.float() - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias
        return out.to(x.dtype)


class Projector(nn.Module):
    """LeWM/MotionJEPA projector: Linear, BatchNorm, GELU, Linear."""

    def __init__(self, dim: int, hidden: int, out: int):
        super().__init__()
        self.inp = nn.Linear(dim, hidden)
        self.bn = MaskedBatchNorm(hidden)
        self.out = nn.Linear(hidden, out)

    def forward(self, x: Tensor, valid: Tensor | None = None, track: bool = True) -> Tensor:
        return self.out(F.gelu(self.bn(self.inp(x), valid, track)))


def prototype_ce(x: Tensor, prototypes: Tensor, target: Tensor) -> Tensor:
    """Per-position cross-entropy (...) of ``target`` under logits
    -||x - c_v||^2 / 2 over the prototypes c_v, in fp32 outside autocast.
    The per-row -||x||^2 / 2 cancels in the softmax and is left out, so the
    logits are the linear x . c_v - ||c_v||^2 / 2 without the expanded
    square's cancellation of terms of order ||x||^2 ~ k. CUDA: the fused
    kernels (``linear_ce.py``, TF32 dots), which never form the (..., V)
    logits."""
    with torch.autocast(x.device.type, enabled=False):
        c = prototypes.float()
        bias = -0.5 * c.square().sum(-1)
        return (linear_cross_entropy if x.is_cuda else linear_ce_reference)(x.float(), c, bias, target)


def sigreg(x: Tensor, valid: Tensor, *, projections: int, knots: int, positions: int, flat: bool = False) -> Tensor:
    """Masked SIGReg (LeJEPA's Epps-Pulley sketch test against N(0, I)), per
    position across the batch as MotionJEPA, over a random subset of
    ``positions`` positions; or ``flat``: every valid row of the (B, T)
    grid as one population (MotionJEPA's flattened variant, statistic scaled
    by its size like every population). x (B, T, k), valid (B, T).
    Populations with fewer than 8 valid rows do not count. Static shapes;
    fp32."""
    b, t, k = x.shape
    if flat:
        xs, w = x.reshape(1, b * t, k).float(), valid.reshape(1, b * t).float()
    else:
        pick = torch.randperm(t, device=x.device)[:positions]
        xs = x[:, pick].transpose(0, 1).float()  # (P, B, k)
        w = valid[:, pick].transpose(0, 1).float()  # (P, B)
    n = w.sum(1)
    eligible = (n >= 8).float()
    a = torch.randn(k, projections, device=x.device)
    a = a / a.norm(dim=0, keepdim=True)
    dt = 3 / (knots - 1)
    grid = torch.arange(knots, device=x.device, dtype=torch.float32) * dt  # 0..3
    trap = torch.full((knots,), 2 * dt, device=x.device)
    trap[[0, -1]] = dt
    window = torch.exp(-grid.square() / 2)
    # The (P, rows, M, K) sketch, summed over rows: fused kernels on CUDA
    # (``sketch.py``), the chunked torch form elsewhere. The projection is
    # the autocast matmul's output, as before the kernels.
    proj = (xs @ a).float()
    wn = (w / n.clamp(min=1)[:, None]).float()
    real, imag = (sketch if proj.is_cuda else reference_sketch)(proj, wn, dt, knots)
    err = (real - window).square() + imag.square()  # (P, M, K)
    statistic = (err @ (trap * window)).mean(-1) * n
    return (statistic * eligible).sum() / eligible.sum().clamp(min=1)


class LatentModel(nn.Module):
    def __init__(self, cfg: LatentConfig):
        super().__init__()
        self.cfg = cfg
        d, k = cfg.dim, cfg.latent_dim
        self.embed = Embedding(cfg.vocab, d)
        window = cfg.encoder_window
        self.encoder = Transformer(d, cfg.heads, cfg.encoder_layers, window or cfg.max_len, causal=window == 0)
        self.encoder_proj = Projector(d, cfg.projector_hidden, k)
        if cfg.anchor == "prototype":
            self.prototypes = nn.Parameter(torch.randn(cfg.vocab, k))
        else:
            self.inverse = nn.Sequential(
                nn.Linear(2 * k, cfg.inverse_hidden), nn.LayerNorm(cfg.inverse_hidden), nn.GELU(),
                nn.Linear(cfg.inverse_hidden, cfg.inverse_hidden), nn.LayerNorm(cfg.inverse_hidden), nn.GELU(),
                nn.Linear(cfg.inverse_hidden, cfg.vocab))
        self.predictor_in = nn.Linear(k, d)
        self.predictor = Transformer(d, cfg.heads, cfg.predictor_layers, cfg.max_len)
        self.mu_proj = Projector(d, cfg.projector_hidden, k)
        if cfg.span_weight:
            # DISReg's difference encoder reads raw input, not the latents.
            self.span_embed = Embedding(cfg.vocab, d)
            self.span_encoder = Transformer(d, cfg.heads, cfg.span_layers, cfg.span_max, causal=False)
            self.span_proj = Projector(d, cfg.projector_hidden, k)
            self.span_length = Embedding(len(cfg.span_lengths), 2 * k)
            self.span_pred = nn.Sequential(
                nn.Linear(2 * k, cfg.inverse_hidden), nn.LayerNorm(cfg.inverse_hidden), nn.GELU(),
                nn.Linear(cfg.inverse_hidden, k))

    # -- pieces -----------------------------------------------------------
    def encode(self, tokens: Tensor, valid: Tensor | None = None, segments: Tensor | None = None) -> Tensor:
        """(B, T) -> (B, T, k). Windowed: latent t is a function of tokens
        t-w+1..t only (left-padded with PAD, and PAD for tokens of an earlier
        segment); no absolute position."""
        w, pad = self.cfg.encoder_window, self.cfg.pad_id
        if w == 0:
            positions, mask = (None, None) if segments is None else segment_layout(segments)
            return self.encoder_proj(self.encoder(self.embed(tokens), positions=positions, mask=mask), valid)
        b, t = tokens.shape
        windows = F.pad(tokens, (w - 1, 0), value=pad).unfold(1, w, 1)  # (B, T, w)
        if segments is not None:
            owner = F.pad(segments, (w - 1, 0), value=-1).unfold(1, w, 1)
            windows = torch.where(owner == owner[..., -1:], windows, pad)
        h = self.encoder.last(self.embed(windows.reshape(b * t, w))).view(b, t, -1)
        return self.encoder_proj(h, valid)

    def predict(self, latents: Tensor, start: int = 0, caches: list[dict] | None = None,
                valid: Tensor | None = None, track: bool = True, positions: Tensor | None = None,
                mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Output t predicts latent t+1: (mu, hidden). ``track``: fold this
        pass's BatchNorm statistics into the running ones (training).
        ``positions``/``mask``: ``segment_layout`` or a padded rollout's."""
        h = self.predictor(self.predictor_in(latents), start, caches, positions, mask)
        return self.mu_proj(h, valid, track), h

    def interface_layers(self) -> tuple[nn.Linear, ...]:
        """Linears that read from or write into the latent or vocabulary
        space: the network's input and output layers. Muon's geometry is for
        the hidden matrices between them (the input embedding and the output
        head stay on AdamW, as in Muon's reference recipe); here the latent
        is both an output (the encoder's target, mu's regression head) and
        an input (predictor, inverse and span heads)."""
        layers = [self.encoder_proj.out, self.predictor_in, self.mu_proj.out]
        if self.cfg.anchor == "inverse":
            layers += [self.inverse[0], self.inverse[-1]]
        if self.cfg.span_weight:
            layers += [self.span_proj.out, self.span_pred[0], self.span_pred[-1]]
        return tuple(layers)

    def new_caches(self) -> list[dict]:
        return [{} for _ in self.predictor.blocks]

    # -- pretraining ------------------------------------------------------
    def loss(self, tokens: Tensor, valid: Tensor, segments: Tensor | None = None,
             scored: Tensor | None = None) -> dict[str, Tensor]:
        """``segments`` (B, T): rows packed with several documents or
        episodes. Each segment attends within itself from position 0, encoder
        windows stop at its start, and span pairs never cross a boundary;
        the last latent of a segment still predicts the next segment's
        opening EOT (the document's end). ``scored`` (B, T), default
        ``valid``: the positions whose latents are targets (prediction,
        anchor, SIGReg); a thinking slot is a valid input with no target."""
        cfg = self.cfg
        slots = scored is not None
        scored = scored & valid if slots else valid
        layout = {} if segments is None else dict(zip(("positions", "mask"), segment_layout(segments)))
        e = self.encode(tokens, valid, segments)
        target = e.detach() if cfg.target_detach else e
        target_valid = scored[:, 1:]
        m = target_valid.unsqueeze(-1).float()
        count = m.sum() * e.shape[-1]

        clean = not (self.training and cfg.latent_noise)

        def noisy(x: Tensor) -> Tensor:
            return x if clean else x + cfg.latent_noise * torch.randn_like(x)

        def score(mu: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
            residual = mu[:, :-1].float() - target[:, 1:].float()
            return (residual.square() * m).sum() / count, residual.detach()

        mu, _ = self.predict(noisy(e), valid=valid, track=clean, **layout)
        if clean:
            predicted = mu.detach()
        else:
            # The monitor probes and the running BatchNorm statistics see
            # clean histories, as at evaluation.
            with torch.no_grad():
                predicted = self.predict(e, valid=valid, **layout)[0]
        pred_tf, residual_tf = score(mu, target)
        preds = [pred_tf]
        means = [mu]
        for _ in range(cfg.self_feed_passes):
            fed = mu[:, :-1].detach()
            # Only predictions that had a target replace inputs: a thinking
            # slot's input stays its own encoding, as in a rollout.
            pick = (torch.rand(e.shape[0], e.shape[1] - 1, 1, device=e.device) < cfg.self_feed_fraction)
            if slots:
                pick = pick & scored[:, 1:, None]
            inputs = torch.cat([e[:, :1], torch.where(pick, fed.to(e.dtype), e[:, 1:])], 1)
            mu, _ = self.predict(noisy(inputs), valid=valid, track=clean, **layout)
            preds.append(score(mu, e.detach())[0])
            means.append(mu)
        pred = torch.stack(preds).mean()

        extra = {}
        if cfg.anchor == "prototype":
            anchored = e + cfg.anchor_noise * torch.randn_like(e) if self.training and cfg.anchor_noise else e
            ce = prototype_ce(anchored, self.prototypes, tokens)
            inverse = (ce * scored).sum() / scored.sum()
            if cfg.predictive_anchor_weight:
                # Against frozen prototypes: the predictor moves toward the
                # token, the decoder never moves toward the predictor.
                fixed = self.prototypes.detach()
                w = target_valid.float()
                terms = []
                for mean in means:
                    ce = prototype_ce(mean[:, :-1], fixed, tokens[:, 1:])
                    terms.append((ce * w).sum() / w.sum())
                extra["predictive_anchor"] = torch.stack(terms).mean()
        else:
            logits = self.inverse(torch.cat([e[:, :-1], e[:, 1:]], -1)).float()
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction="none")
            inverse = (ce * target_valid.reshape(-1)).sum() / target_valid.sum()
        sig = sigreg(e, scored, projections=cfg.sigreg_projections, knots=cfg.sigreg_knots,
                     positions=cfg.sigreg_positions, flat=cfg.sigreg_flat)
        total = pred + cfg.inverse_weight * inverse + cfg.sigreg_weight * sig
        if extra:
            total = total + cfg.predictive_anchor_weight * extra["predictive_anchor"]
        span = {}
        if cfg.span_weight:
            span = self.span_terms(tokens, valid, e, segments, scored if slots else None)
            total = total + cfg.span_weight * span["span_pred"] + cfg.span_sigreg_weight * span["span_sigreg"]
        with torch.no_grad():
            copy = ((e[:, :-1].float() - e[:, 1:].float()).square() * m).sum() / count
            vm = valid.unsqueeze(-1).float()
            latent_rms = (e.float().square() * vm).sum().div(vm.sum() * e.shape[-1]).sqrt()
        return {"loss": total, "pred": pred, "pred_tf": pred_tf, "pred_fed": preds[-1], "inverse": inverse,
                "sigreg": sig, **span, **extra, "copy_mse": copy, "latent_rms": latent_rms,
                "residual_rms": residual_tf.square().mul(m).sum().div(count).sqrt(),
                "latents": e.detach(), "predicted": predicted}


    def span_terms(self, tokens: Tensor, valid: Tensor, e: Tensor, segments: Tensor | None = None,
                   scored: Tensor | None = None) -> dict[str, Tensor]:
        """DISReg over spans: ``span_pairs`` random (t, K) per row with
        t + K inside the row's valid prefix and one segment, and t..t+K all
        ``scored`` (no thinking slot); D embeds tokens t+1..t+K (PAD
        after K, mean over the K real tokens), SIGReg shapes D's embeddings
        flat, and span_pred(e_t, e_{t+K}, K) regresses them."""
        cfg = self.cfg
        b, t = tokens.shape
        lengths = torch.tensor(cfg.span_lengths, device=tokens.device)
        which = torch.randint(len(lengths), (b, cfg.span_pairs), device=tokens.device)
        span = lengths[which]
        room = valid.sum(1, keepdim=True) - span  # starts 0..room-1 keep t + K valid
        ok = room >= 1
        start = (torch.rand(b, cfg.span_pairs, device=tokens.device) * room.clamp(min=1)).long()
        if segments is not None:
            ok = ok & (segments.gather(1, start) == segments.gather(1, (start + span).clamp(max=t - 1)))
        if scored is not None:
            unscored = (valid & ~scored).long()
            seen = unscored.cumsum(1)
            inside_count = seen.gather(1, (start + span).clamp(max=t - 1)) - seen.gather(1, start) + unscored.gather(1, start)
            ok = ok & (inside_count == 0)
        offsets = torch.arange(cfg.span_max, device=tokens.device)
        inside = offsets < span[..., None]
        index = (start[..., None] + 1 + offsets).clamp(max=t - 1)
        window = torch.where(inside, tokens.gather(1, index.view(b, -1)).view(index.shape), cfg.pad_id)
        h = self.span_encoder(self.span_embed(window.view(-1, cfg.span_max)))
        w = inside.view(-1, cfg.span_max, 1).float()
        pooled = ((h * w).sum(1) / w.sum(1)).view(b, cfg.span_pairs, -1)
        d = self.span_proj(pooled, ok).float()
        ends = torch.cat([e.gather(1, start[..., None].expand(-1, -1, e.shape[-1])),
                          e.gather(1, (start + span)[..., None].expand(-1, -1, e.shape[-1]))], -1)
        predicted = self.span_pred(ends + self.span_length(which)).float()
        okf = ok.float()
        mse = ((predicted - d).square().mean(-1) * okf).sum() / okf.sum().clamp(min=1)
        sig = sigreg(d, ok, projections=cfg.sigreg_projections, knots=cfg.sigreg_knots,
                     positions=cfg.span_pairs, flat=True)
        return {"span_pred": mse, "span_sigreg": sig}


class Decoder(nn.Module):
    """Detached readout: latent -> logits over the vocabulary."""

    def __init__(self, latent_dim: int, vocab: int, hidden: int = 0):
        super().__init__()
        self.net = nn.Linear(latent_dim, vocab) if hidden == 0 else nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, vocab))

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class PrototypeDecoder(nn.Module):
    """The prototype anchor read as a decoder: -||z - c_v||^2 / 2 up to the
    per-row constant -||z||^2 / 2, which leaves softmax and argmax unchanged.
    It shares the model's prototypes rather than copying them."""

    def __init__(self, prototypes: nn.Parameter):
        super().__init__()
        self.prototypes = prototypes

    def forward(self, z: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            c = self.prototypes.float()
            return z.float() @ c.T - 0.5 * c.square().sum(-1)


THOUGHTS = ("none", "carry", "carry_detached")


class TokenLM(nn.Module):
    """Matched token control: a plain causal LM with a tied head.

    ``thought = "carry"``: continuous thought on the thinking slots. A slot's
    input is its embedding plus ``carry(h)``, where h is the final-normed
    hidden state at the position before it (the state the head reads), so K
    slots chain K full passes through the body (6K serial layers) without
    quantizing through the vocabulary. ``carry`` is zero-initialized: a fresh
    carry model computes exactly what the pause-slot model (``"none"`` with
    slots) computes. The chain is trained end to end, by backpropagation
    through every slot's carry (continuous thoughts are differentiable,
    unlike sampled tokens).

    ``"carry_detached"`` is the same model with the chain's gradient cut at
    every carried state: the carry and each slot learn to read the state
    before them, but no position is trained to write a state for a later
    slot. Against ``"carry"`` it isolates what backpropagation through the
    chain teaches the writer.

    ``slot_id`` (any model trained with thinking slots): the slot is a
    structural input, never an output, so its logit is masked (zero
    probability); the pause and
    carry arms then differ only in what a slot reads."""

    def __init__(self, vocab: int, dim: int, heads: int, layers: int, max_len: int, thought: str = "none",
                 slot_id: int | None = None):
        super().__init__()
        if thought not in THOUGHTS:
            raise ValueError(f"thought must be one of {THOUGHTS}")
        if thought != "none" and slot_id is None:
            raise ValueError("a carry model needs the slot id")
        self.thought, self.slot_id = thought, slot_id
        self.embed = Embedding(vocab, dim)
        # The table is also the output head: nn.Embedding's N(0, 1) makes the
        # initial logit of the current token ~dim (110 nats initial CE
        # against 5.5 uniform).
        nn.init.normal_(self.embed.weight, std=0.02)
        self.body = Transformer(dim, heads, layers, max_len)
        if self.carries:
            self.carry = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.carry.weight)

    def forward(self, tokens: Tensor, start: int = 0, caches: list[dict] | None = None,
                positions: Tensor | None = None, mask: Tensor | None = None, carried: Tensor | None = None,
                passes: int | None = None) -> Tensor:
        return self.logits(self.hidden(tokens, start, caches, positions, mask, carried, passes))

    def logits(self, h: Tensor) -> Tensor:
        """The tied output head on hidden states ``h``."""
        logits = h @ self.embed.weight.T
        if self.slot_id is not None:
            # Emitted, a slot would start a carry chain the slot run's passes
            # do not resolve; under pause, its output gradient would move the
            # tied slot embedding. The dtype's minimum rather than -inf: its
            # probability is still exactly 0, and p log p and KL terms stay 0
            # rather than 0 * -inf.
            logits[..., self.slot_id] = torch.finfo(logits.dtype).min
        return logits

    @property
    def carries(self) -> bool:
        return self.thought != "none"

    def hidden(self, tokens: Tensor, start: int = 0, caches: list[dict] | None = None,
               positions: Tensor | None = None, mask: Tensor | None = None, carried: Tensor | None = None,
               passes: int | None = None) -> Tensor:
        """Final-normed hidden states. Incremental (cached) calls pass a
        slot's ``carried`` (B, T, dim) state, the previous position's hidden
        output, themselves; without it their tokens must hold no slot. A full-sequence call of a carry model resolves the
        slot chain in ``passes`` extra parallel passes (each slot's input
        reads the previous pass's hidden state before it; a run of K slots is
        exact after K passes)."""
        x = self.embed(tokens)
        if not self.carries:
            return self.body(x, start, caches, positions, mask)
        slot = (tokens == self.slot_id)[..., None]
        if carried is not None or caches is not None:
            if carried is not None:
                x = x + torch.where(slot, self.carry(carried.to(x.dtype)), 0.0)
            return self.body(x, start, caches, positions, mask)
        if passes is None:
            raise ValueError("a full-sequence carry forward needs the slot run length (passes)")
        h = self.body(x, start, None, positions, mask)
        for _ in range(passes):
            previous = F.pad(h[:, :-1], (0, 0, 1, 0))
            if self.thought == "carry_detached":
                previous = previous.detach()
            h = self.body(x + torch.where(slot, self.carry(previous), 0.0), start, None, positions, mask)
        return h

    def loss(self, tokens: Tensor, valid: Tensor, segments: Tensor | None = None,
             scored: Tensor | None = None, passes: int | None = None) -> dict[str, Tensor]:
        """``scored`` (B, T), default ``valid``: target positions (a
        thinking slot is an input, never a target)."""
        layout = {} if segments is None else dict(zip(("positions", "mask"), segment_layout(segments[:, :-1])))
        logits = self(tokens[:, :-1], passes=passes, **layout).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction="none")
        m = (valid if scored is None else scored & valid)[:, 1:].reshape(-1)
        # where, not a product: a carry model's slot targets (never scored) have infinite CE.
        loss = torch.where(m, ce, 0.0).sum() / m.sum()
        out = {"loss": loss, "ce": loss.detach()}
        if self.carries:
            # Its growth under fixed-norm optimizer steps is not evidence of
            # use; the evaluation's zero / foreign ablations are.
            out["carry_norm"] = self.carry.weight.detach().norm()
        return out


@dataclass
class LatentRollout:
    """Free-running latent episode. ``latents[:, j]`` is completion latent j
    (the state after completion token j), drawn as mu + scale * eps;
    ``tokens[:, j]`` is its decoded token; ``valid`` marks slots through the
    first decoded EOS."""

    numbers: Tensor
    prompt_latents: Tensor
    latents: Tensor
    means: Tensor
    noise: Tensor
    tokens: Tensor
    valid: Tensor
    rewards: Tensor
    group: int = 1

    @property
    def think(self) -> Tensor:
        """Slots before the first decoded END_THINK (the think span)."""
        return (self.tokens == END_THINK).long().cumsum(1) == 0


@torch.no_grad()
def rollout(model: LatentModel, decoder: Decoder, task: SumTask, numbers: Tensor, *, noise_scale: float = 0.0,
            generator: torch.Generator | None = None, max_completion: int | None = None,
            prefix: Tensor | None = None, group: int = 1, branch_at: int = 0,
            bottleneck: bool = False) -> LatentRollout:
    """Encode the prompt, then roll the predictor forward on its own latents
    with a KV cache, decoding each latent with the detached decoder. Each
    latent is mu + noise_scale * eps (noise_scale per latent dimension); eval
    reads the mean (noise_scale 0).

    ``bottleneck``: the token-bottleneck control. The predictor consumes the
    encoding of the decoded text instead of its own latent, so nothing but
    the tokens survives from one step to the next; the gap to the plain run
    is what the latent carries beyond its tokens.

    Branching: the first ``branch_at`` completion latents are shared per
    prompt (forced to ``prefix`` (B, P, k) when given, P = branch_at), then
    each prompt expands into ``group`` continuations, so a group differs only
    in the noise from the branch point on. Rows come out prompt-major
    (B * group); ``numbers`` is repeated to match."""
    if model.training or decoder.training:
        raise ValueError("rollout runs the latent model and decoder in eval mode")
    device = next(model.parameters()).device
    numbers = numbers.to(device)
    if prefix is not None:
        branch_at = prefix.shape[1]
    prompts = task.build(numbers)[0][:, : task.prompt_length]
    batch, plen = prompts.shape
    steps = max_completion or task.max_completion
    if not 0 <= branch_at < steps:
        raise ValueError("branch point must precede the last completion slot")
    prompt_latents = model.encode(prompts)
    caches = model.new_caches()
    mu = model.predict(prompt_latents, 0, caches)[0][:, -1].float()
    k = prompt_latents.shape[-1]
    rows = batch

    def alloc(*shape, **kw):
        return torch.zeros(rows, steps, *shape, device=device, **kw)

    latents, means, noise = alloc(k), alloc(k), alloc(k)
    tokens = torch.full((rows, steps), PAD, dtype=torch.long, device=device)
    valid = alloc(dtype=torch.bool)
    done = torch.zeros(rows, dtype=torch.bool, device=device)
    history = prompts
    window = model.cfg.encoder_window
    for j in range(steps):
        if j == branch_at and group > 1:
            rep = lambda x: x.repeat_interleave(group, 0)  # noqa: E731
            for cache in caches:
                cache["k"], cache["v"] = rep(cache["k"]), rep(cache["v"])
            mu, done, history = rep(mu), rep(done), rep(history)
            latents, means, noise = rep(latents), rep(means), rep(noise)
            tokens, valid = rep(tokens), rep(valid)
            rows = batch * group
        if prefix is not None and j < branch_at:
            eps = torch.zeros(rows, k, device=device)
            z = prefix[:, j].float()
        else:
            eps = torch.randn(rows, k, device=device, generator=generator) if noise_scale else \
                torch.zeros(rows, k, device=device)
            z = mu + noise_scale * eps
        latents[:, j], means[:, j], noise[:, j] = z, mu, eps
        token = decoder(z).argmax(-1)
        tokens[:, j] = torch.where(done, torch.full_like(token, PAD), token)
        valid[:, j] = ~done
        done = done | (token == EOS)
        if j == steps - 1 or (j >= branch_at and bool(done.all())):
            break
        fed = z
        if bottleneck:
            history = torch.cat([history, token[:, None]], 1)
            fed = model.encode(history[:, -window:] if window else history)[:, -1].float()
        mu = model.predict(fed[:, None], plen + j, caches)[0][:, 0].float()
    width = int(valid.any(0).nonzero().max()) + 1
    cut = lambda x: x[:, :width]  # noqa: E731
    numbers = numbers.repeat_interleave(rows // batch, 0)
    prompt_latents = prompt_latents.repeat_interleave(rows // batch, 0)
    rewards = task.grade(cut(tokens).cpu(), numbers.cpu()).to(device)
    return LatentRollout(numbers, prompt_latents, cut(latents), cut(means), cut(noise),
                         cut(tokens), cut(valid), rewards, rows // batch)


@torch.no_grad()
def token_rollout(lm: TokenLM, task: SumTask, numbers: Tensor, *, temperature: float = 1.0,
                  generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    """Completions of the token control (KV cache; temperature 0 is greedy).
    Returns tokens, rewards."""
    if lm.training:
        raise ValueError("token_rollout runs in eval mode")
    device = next(lm.parameters()).device
    prompts = task.build(numbers.to(device))[0][:, : task.prompt_length]
    batch, plen = prompts.shape
    caches = [{} for _ in lm.body.blocks]
    logits = lm(prompts, 0, caches)[:, -1]
    tokens = torch.full((batch, task.max_completion), PAD, dtype=torch.long, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    for j in range(task.max_completion):
        if temperature == 0:
            token = logits.argmax(-1)
        else:
            token = torch.multinomial((logits.float() / temperature).softmax(-1), 1, generator=generator)[:, 0]
        tokens[:, j] = torch.where(done, torch.full_like(token, PAD), token)
        done = done | (token == EOS)
        if j == task.max_completion - 1 or bool(done.all()):
            break
        logits = lm(token[:, None], plen + j, caches)[:, -1]
    return tokens, task.grade(tokens.cpu(), numbers.cpu())


def config_dict(cfg: LatentConfig) -> dict:
    return asdict(cfg)


def param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
