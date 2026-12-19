"""One attention layer that reads the context, with a nonlinear readout.

Keys embed their token, the token before them, and their distance from the end
of the context, so one layer can do cue matching (``retrieve``), positional
reads (``local``) and spread reads (``average``) without an induction circuit.
Queries embed their token. The readout is a pre-norm MLP block and an
unembedding, so the loss is a nonlinear function of each head's output and the
first-order advantage ``A_j`` is only an approximation of the true effect of
reading key j. That gap is what separates the ``posterior`` rule (first order)
from ``marg`` (exact counterfactual reads).

Ensembles. One ``CreditSim`` holds E independent members (one per seed): every
parameter has a leading member dimension, and every batch-leading tensor is
folded as ``(E * B, ...)`` with rows grouped by member, member 0 first. The
parameterised layers (``ensemble.py``) apply each member's weights to its own
rows, and everything else is per row, so a member trains exactly as the same
seed would alone; AdamW is elementwise, so the stacked optimizer is E
independent ones. The point is speed: the model is far too small to fill a
GPU, and an ensemble launches each kernel once for all members.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import jacrev, vmap

from .mixture import distill_loss, mixture_terms, record_mixture
from .credit import CreditSoftmax, SplitTemperatureSoftmax, CreditSpec, CreditState, NaturalQuery, posterior
from .ensemble import (
    EnsembleEmbedding, EnsembleLayerNorm, EnsembleLinear, by_member, member_generator, member_means, normal_,
)
from .task import TASKS, Batch


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 64
    n_heads: int = 4
    mlp_mult: int = 2
    init_std: float = 0.02
    # Frozen unit-variance random embeddings put tokens in superposition
    # (many more tokens than dimensions) and leave all learning to the shared
    # projections, as in a layer that reads a residual stream. Trainable
    # embedding rows would give every cue its own Adam-normalised parameters,
    # so no update would compete with another for share.
    train_embeddings: bool = True
    # Cosine between a cue's frozen embedding and its sibling's (decoy tasks).
    sibling_similarity: float = 0.8
    # modded-nanogpt attention (track_1_short/model/attention.py): q and k are
    # RMS-normalised per head with no gain, and the logit is a fixed scale times
    # q.k, so a head has no learnable temperature. Its 0.13 at head width 64 is
    # a logit of 0.13 * 64 = 8.32 times cos(q, k); the sim keeps that range,
    # ``qk_logit_max``, rather than the scale, since its heads are 16 wide.
    qk_norm: bool = False
    qk_logit_max: float = 8.32
    # The cap as a commitment bound instead: the largest mass a head can put on
    # one key whose cosine is 1 when the other T - 1 keys have cosine 0,
    # cap = log((T - 1) m / (1 - m)). It grows with log T, as modded-nanogpt
    # raises its scale when the window grows; 0 uses qk_logit_max as given.
    # At T = 512, m = 0.9 gives 8.43, close to modded-nanogpt's 8.32.
    qk_max_mass: float = 0.0
    # A learnable per-head temperature beta_h = cap * exp(rho_h), rho_h = 0 at
    # init, trained by the exact gradient and not bounded: the head's
    # confidence. Needs qk_norm, which leaves the direction to W_q and W_k.
    qk_scale_learned: bool = False
    # Reference temperature for the direction's credit
    # (credit.SplitTemperatureSoftmax); 0 is the exact gradient. Needs qk_norm.
    qk_credit_scale: float = 0.0
    # modded-nanogpt's per-head sigmoid gate on each head's read, from the
    # query's input (zero-initialised, so it starts at 0.5).
    head_gate: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must divide into heads")
        if not 0.0 <= self.qk_max_mass < 1.0 or (self.qk_max_mass and not self.qk_norm):
            raise ValueError("qk_max_mass must be in [0, 1) and needs qk_norm")
        if (self.qk_scale_learned or self.qk_credit_scale) and not self.qk_norm:
            raise ValueError("a learned temperature or a reference credit temperature needs qk_norm")
        if self.qk_credit_scale < 0:
            raise ValueError("qk_credit_scale must be >= 0")

    def qk_cap(self, context_len: int) -> float:
        if self.qk_max_mass:
            m = self.qk_max_mass
            return math.log((context_len - 1) * m / (1 - m))
        return self.qk_logit_max

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Forward:
    logits: torch.Tensor  # (B, Q, C)
    scores: torch.Tensor  # (B, H, Q, T)
    attn: torch.Tensor  # (B, H, Q, T)
    v: torch.Tensor  # (B, H, T, dh)
    heads: torch.Tensor  # (B, H, Q, dh) per-head read
    contrib: torch.Tensor  # (B, H, Q, d) per-head output after W_o
    resid: torch.Tensor  # (B, Q, d) readout input
    routing: Any = None  # sparse.Routing when the model has a router
    members: int = 1  # rows are folded (E * B), member-major
    gate: torch.Tensor | None = None  # (B, H, Q, 1) per-head output gate; heads holds the ungated read
    # The score's inputs, for the attention-Fisher preconditioner (natural.py):
    # the normed query and key inputs (B, Q, d), (B, T, d), and q, k (B, H, *, dh)
    # as they enter the scores.
    qin: torch.Tensor | None = None
    kin: torch.Tensor | None = None
    q: torch.Tensor | None = None
    k: torch.Tensor | None = None


class CreditSim(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_out: int,
        context_len: int,
        cfg: ModelConfig,
        sibling_pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
        seeds: tuple[int, ...] = (0,),
    ):
        super().__init__()
        self.cfg = cfg
        self.qk_cap = cfg.qk_cap(context_len)
        self.seeds = tuple(seeds)
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("an ensemble needs distinct seeds")
        # A sparse.SparseRouter, when set, restricts each query to routed clusters
        # (see sparse.py). Only the learned router has parameters, and they are
        # its own; dense runs leave it None.
        self.router = None
        # A scout.Scout, when set, predicts every key's advantage for the scout
        # credit rule. It reads detached features and never changes the read.
        self.scout = None
        # A mixture.MixtureScout, when set: exact hard-attention evidence that is
        # never read, which head 0 is distilled toward.
        self.mixture = None
        self.sibling_pairs = sibling_pairs
        E, d, H, dh = len(self.seeds), cfg.d_model, cfg.n_heads, cfg.d_head
        self.tok_emb = EnsembleEmbedding(E, vocab_size, d)
        self.prev_emb = EnsembleEmbedding(E, vocab_size, d)
        self.pos_emb = EnsembleEmbedding(E, context_len, d)
        self.query_emb = nn.Parameter(torch.zeros(E, d))
        # Keys and values get separate norms: a shared one would let a rule that
        # inflates the key gradient also take over the values' normalisation.
        self.ln_k = EnsembleLayerNorm(E, d)
        self.ln_v = EnsembleLayerNorm(E, d)
        self.ln_q = EnsembleLayerNorm(E, d)
        self.wq = EnsembleLinear(E, d, H * dh, bias=False)
        self.wk = EnsembleLinear(E, d, H * dh, bias=False)
        self.wv = EnsembleLinear(E, d, H * dh, bias=False)
        self.wo = EnsembleLinear(E, H * dh, d, bias=False)
        self.head_gate = EnsembleLinear(E, d, H) if cfg.head_gate else None
        # log temperature per member and head, relative to the cap
        self.qk_log_scale = nn.Parameter(torch.zeros(E, H)) if cfg.qk_scale_learned else None
        # The training loop turns the split credit off through a lock, so a
        # locked arm starts from the exact rule's state.
        self.split_credit = True
        if cfg.mlp_mult:
            self.mlp = nn.Sequential(
                EnsembleLayerNorm(E, d), EnsembleLinear(E, d, cfg.mlp_mult * d), nn.GELU(),
                EnsembleLinear(E, cfg.mlp_mult * d, d),
            )
        else:
            self.mlp = None
        self.ln_f = EnsembleLayerNorm(E, d)
        self.unembed = EnsembleLinear(E, d, n_out)
        self.reset_parameters()

    @property
    def members(self) -> int:
        return len(self.seeds)

    def reset_parameters(self) -> None:
        """Each member is initialised from its own seed's generator, in a fixed
        order, so a member's weights do not depend on the rest of the ensemble."""
        for e, seed in enumerate(self.seeds):
            self._reset_member(e, member_generator(seed))

    @torch.no_grad()
    def _reset_member(self, e: int, gen: torch.Generator) -> None:
        cfg = self.cfg
        std = cfg.init_std if cfg.train_embeddings else 1.0
        embeddings = (self.tok_emb.weight, self.prev_emb.weight, self.pos_emb.weight, self.query_emb)
        for emb in embeddings:
            normal_(emb[e], std, gen)
            emb.requires_grad_(cfg.train_embeddings)
        if self.sibling_pairs is not None:
            cues, siblings = self.sibling_pairs
            rho = cfg.sibling_similarity
            w = self.tok_emb.weight[e]
            w[siblings] = rho * w[cues] + (1 - rho**2) ** 0.5 * w[siblings]
        if not cfg.train_embeddings:
            # A key's previous-token feature is a fixed rotation of that token's
            # embedding, as a previous-token head would write it, so cue matching
            # is a linear map at full width. A narrow head can still be capacity
            # limited with many cues; the oracle_attn control measures that.
            rotation, _ = torch.linalg.qr(torch.randn(cfg.d_model, cfg.d_model, generator=gen, dtype=torch.float64))
            self.prev_emb.weight[e] = self.tok_emb.weight[e] @ rotation.to(self.tok_emb.weight.dtype)
        for lin in (self.wq, self.wk, self.wv, self.wo, self.unembed):
            normal_(lin.weight[e], cfg.d_model**-0.5, gen)
        if self.head_gate is not None:  # no draws, so the rest of the init is unchanged
            self.head_gate.weight[e].zero_()
            self.head_gate.bias[e].zero_()
        if self.qk_log_scale is not None:
            self.qk_log_scale[e].zero_()
        self.unembed.bias[e].zero_()
        for norm in (self.ln_k, self.ln_v, self.ln_q, self.ln_f):
            norm.reset_member(e)
        if self.mlp is not None:
            self.mlp[0].reset_member(e)
            normal_(self.mlp[1].weight[e], cfg.d_model**-0.5, gen)
            self.mlp[1].bias[e].zero_()
            self.mlp[3].weight[e].zero_()
            self.mlp[3].bias[e].zero_()

    def readout(self, resid: torch.Tensor) -> torch.Tensor:
        """Logits from folded readout inputs (E * N, ..., d)."""
        h = resid if self.mlp is None else resid + self.mlp(resid)
        return self.unembed(self.ln_f(h))

    def readout_params(self) -> dict[str, torch.Tensor]:
        """The readout's stacked parameters, (E, ...) each."""
        names = ("mlp", "ln_f", "unembed")
        return {n: p for n, p in self.named_parameters() if n.split(".")[0] in names}

    def frozen_readout(self, resid: torch.Tensor) -> torch.Tensor:
        """The readout with parameters detached: gradients reach only its input."""
        params = {n: p.detach() for n, p in self.readout_params().items()}
        E = self.members
        out = vmap(self._call_readout)(params, resid.reshape(E, -1, resid.shape[-1]))
        return out.reshape(*resid.shape[:-1], -1)

    def _call_readout(self, params: dict[str, torch.Tensor], resid: torch.Tensor) -> torch.Tensor:
        """One member's readout, from that member's parameters (no member dimension)."""
        h = resid
        if self.mlp is not None:
            x = F.layer_norm(h, (h.shape[-1],), params["mlp.0.weight"], params["mlp.0.bias"])
            x = F.linear(x, params["mlp.1.weight"], params["mlp.1.bias"])
            x = F.linear(F.gelu(x), params["mlp.3.weight"], params["mlp.3.bias"])
            h = h + x
        h = F.layer_norm(h, (h.shape[-1],), params["ln_f.weight"], params["ln_f.bias"])
        return F.linear(h, params["unembed.weight"], params["unembed.bias"])

    def head_out_weights(self) -> torch.Tensor:
        """W_o split by head: (E, H, d, dh)."""
        H, dh = self.cfg.n_heads, self.cfg.d_head
        return self.wo.weight.view(self.members, self.cfg.d_model, H, dh).permute(0, 2, 1, 3)

    def head_out(self, x: torch.Tensor, detach: bool = False) -> torch.Tensor:
        """Each head's read mapped through its slice of W_o: (E * B, H, N, dh) -> (E * B, H, N, d)."""
        w = self.head_out_weights()
        w = w.detach() if detach else w
        out = torch.einsum("mbhne,mhde->mbhnd", by_member(x, self.members), w)
        return out.reshape(*x.shape[:-1], -1)

    @torch.no_grad()
    def label_jacobian(self, resid: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Label-centred readout Jacobian with respect to each head's read,
        ``G - p . G``, (E * B, H, Q, C, dh): ``G[y] . u`` is the logit change of
        label y when head h's read moves by u."""
        B, Q, d = resid.shape
        E = self.members
        params = {n: q.detach() for n, q in self.readout_params().items()}
        rows = resid.detach().reshape(E, -1, d)
        jac = vmap(vmap(jacrev(self._call_readout, argnums=1), in_dims=(None, 0)))(params, rows)  # (E, BQ/E, C, d)
        jac = jac.reshape(E, B // E, Q, -1, d)
        g = torch.einsum("mbqcd,mhde->mbhqce", jac, self.head_out_weights().detach()).flatten(0, 1)
        return g - (p[:, None, :, :, None] * g).sum(-2, keepdim=True)

    def forward(
        self, batch: Batch, spec: CreditSpec | None = None, state: CreditState | None = None
    ) -> Forward:
        spec = spec or CreditSpec()
        B, T = batch.tokens.shape
        Q = batch.queries.shape[1]
        H, dh = self.cfg.n_heads, self.cfg.d_head

        E = self.members
        if B % E:
            raise ValueError(f"a batch of {B} rows does not fold into {E} members")
        dist = torch.arange(T - 1, -1, -1, device=batch.tokens.device)
        pos = self.pos_emb.weight[:, dist]  # (E, T, d)
        x = self.tok_emb(batch.tokens) + self.prev_emb(batch.prev)
        x = (by_member(x, E) + pos[:, None]).flatten(0, 1)
        xq = (by_member(self.tok_emb(batch.queries), E) + self.query_emb[:, None, None]).flatten(0, 1)
        qin = self.ln_q(xq)

        q = self.wq(qin).view(B, Q, H, dh).transpose(1, 2)
        kin = self.ln_k(x)
        k = self.wk(kin).view(B, T, H, dh).transpose(1, 2)
        vin = self.ln_v(x)
        v = self.wv(vin).view(B, T, H, dh).transpose(1, 2)
        if spec.natq:
            q = NaturalQuery.apply(q, k, spec.natq_damping, spec.natq_norm_restore)

        split = None
        if self.cfg.qk_norm:
            q, k = F.rms_norm(q, (dh,)), F.rms_norm(k, (dh,))
            cos = q @ k.transpose(-1, -2) / dh
            beta = torch.full((E, H), self.qk_cap, device=cos.device, dtype=cos.dtype)
            if self.qk_log_scale is not None:
                beta = beta * self.qk_log_scale.exp()
            beta = beta[:, None, :, None, None].expand(E, B // E, H, 1, 1).reshape(B, H, 1, 1)
            scores = beta * cos
            if self.cfg.qk_credit_scale and self.split_credit and self.training:
                split = (cos, beta)
        else:
            scores = q @ k.transpose(-1, -2) / dh**0.5
        if state is not None and self.mixture is not None:
            state.mix_log_prior, state.mix_loglik = self.mixture(qin, kin, vin)
        if state is not None and self.scout is not None:
            state.scout_pred = self.scout(qin, kin)
            state.keep_advantage = True
        routing = None
        if self.router is not None:
            routing = self.router.route(self, batch, xq, qin, kin, q, k, v)
            routing.raw_scores = scores.detach()
            scores = scores.masked_fill(~routing.attend, float("-inf"))
            if state is not None:
                state.read_mask = routing.attend
        if split is not None:
            if spec.score_rule != "vanilla" or spec.credit_guard or self.router is not None:
                raise ValueError("the split temperature is its own credit rule; use it with vanilla")
            attn = SplitTemperatureSoftmax.apply(*split, self.cfg.qk_credit_scale, state)
        elif state is not None:
            attn = CreditSoftmax.apply(scores, state)
        else:
            attn = torch.softmax(scores, -1)
        read_attn = attn.detach() if spec.marg_scores_only else attn
        heads = read_attn @ v
        gate = None
        if self.head_gate is not None:
            gate = torch.sigmoid(self.head_gate(qin)).transpose(1, 2)[..., None]  # (B, H, Q, 1)
        contrib = self.head_out(heads if gate is None else heads * gate)
        resid = xq + contrib.sum(1)
        return Forward(self.readout(resid), scores, attn, v, heads, contrib, resid, routing, E, gate, qin, kin, q, k)

    def reread(self, fwd: Forward, attn: torch.Tensor) -> torch.Tensor:
        """Logits when every head reads ``attn`` (B, H, Q, T) instead of
        ``fwd.attn``, with the same values, gates, query and readout."""
        heads = attn @ fwd.v
        contrib = self.head_out(heads if fwd.gate is None else heads * fwd.gate)
        resid = fwd.resid - fwd.contrib.sum(1) + contrib.sum(1)
        return self.readout(resid)

    def counterfactual_logp(
        self, fwd: Forward, targets: torch.Tensor, mode: str, keys: torch.Tensor | None = None
    ) -> torch.Tensor:
        """log p(target | head h reads key j alone, other heads unchanged).

        Returns (B, H, Q, T), or (B, H, Q, K) for the key indices ``keys``
        (B, H, Q, K). ``mode``: ``full`` keeps every gradient; ``credit``
        detaches everything here, so a loss built on it trains only the
        attention scores it is combined with; ``evaluator`` detaches the rest
        of the residual, so it trains only the read key's value, W_o and the
        readout.
        """
        if mode not in ("full", "credit", "evaluator"):
            raise ValueError(f"unknown counterfactual mode {mode!r}")
        credit_only = mode == "credit"
        v, resid, contrib = fwd.v, fwd.resid, fwd.contrib
        if credit_only:
            v = v.detach()
        if mode != "full":
            resid, contrib = resid.detach(), contrib.detach()
        v_out = self.head_out(v, detach=credit_only)[:, :, None]  # (B, H, 1, T, d)
        if fwd.gate is not None:  # the gate belongs to the query side, which only ``full`` trains
            gate = fwd.gate if mode == "full" else fwd.gate.detach()
            v_out = v_out * gate[..., None, :]  # (B, H, Q, T, d)
        if keys is not None:
            B, H, Q, K = keys.shape
            v_out = v_out.expand(B, H, Q, -1, -1).gather(3, keys[..., None].expand(B, H, Q, K, v_out.shape[-1]))
        resid_cf = resid[:, None, :, None, :] - contrib[:, :, :, None, :] + v_out
        readout = self.frozen_readout if credit_only else self.readout
        logp = torch.log_softmax(readout(resid_cf), dim=-1)
        idx = targets[:, None, :, None, None].expand(*logp.shape[:-1], 1)
        return logp.gather(-1, idx)[..., 0]

    @torch.no_grad()
    def advantage_factors(self, fwd: Forward, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Factors of the first-order advantage of every key under every label.

        ``A_j(y) = (G[y] - p . G) . u_j``, where ``G = J_h`` is the readout Jacobian
        with respect to head h's read, (B, H, Q, C, dh), and ``u_j = v_j - y_h``
        is the change in that read from moving all of its mass onto key j,
        (B, H, Q, T, dh). ``G[y] . u_j`` is the logit change of label y, so for
        the observed label this equals the advantage the backward reads off
        ``dL/da``. Returns the label-centred ``G - p . G`` and ``u``.
        """
        g = self.label_jacobian(fwd.resid, p)
        u = fwd.v.detach()[:, :, None] - fwd.heads.detach()[..., None, :]
        if fwd.gate is not None:
            u = u * fwd.gate.detach()[..., None]
        return g, u

    def label_advantages(self, fwd: Forward, p: torch.Tensor) -> torch.Tensor:
        """A_j(y) for every label and key, (B, H, Q, C, T)."""
        g, u = self.advantage_factors(fwd, p)
        return g @ u.transpose(-1, -2)


def member_streams(generators: Sequence[torch.Generator] | None, members: int) -> list[torch.Generator | None]:
    """One random stream per member; None draws from the global generator."""
    if generators is None:
        return [None] * members
    if len(generators) != members:
        raise ValueError(f"{len(generators)} generators for {members} members")
    return list(generators)


def fill_calibration(
    model: CreditSim, fwd: Forward, state: CreditState, generators: Sequence[torch.Generator] | None
) -> None:
    """Compute the posterior rule's sigma2 or baseline from labels drawn from the model.

    Only ``expected`` needs every label's advantage; it costs C posteriors per
    row and serves as the exact reference for ``sampled``, which is what a
    large vocabulary could afford. ``generators`` has one stream per member.
    """
    spec = state.spec
    p = torch.softmax(fwd.logits.detach(), -1)  # (B, Q, C)
    g, u = model.advantage_factors(fwd, p)  # (B, H, Q, C, dh), (B, H, Q, T, dh)
    if spec.calibration == "gaussian":
        # Var_y A_j(y) = u_j^T Cov u_j with Cov = sum_y p_y g_y g_y^T (g is centred).
        cov = torch.einsum("bqc,bhqcd,bhqce->bhqde", p, g, g)
        state.sigma2 = ((u @ cov) * u).sum(-1)
        return
    a = fwd.attn.detach()[..., None, :]  # (B, H, Q, 1, T)
    if spec.calibration == "expected":
        adv = g @ u.transpose(-1, -2)  # (B, H, Q, C, T), zero mean under p (g is centred)
        if spec.probe_bonus > 0:
            sigma = (p[:, None, :, :, None] * adv.square()).sum(-2).sqrt()
            state.probe = spec.probe_bonus * sigma
            record_probe(fwd.attn.detach(), state)
        r = posterior(a, adv, spec.beta, spec.prior_power, state.read_mask, state.probe)
        state.baseline = (p[:, None, :, :, None] * r).sum(-2)
        return
    B, Q, C = p.shape
    K = spec.calibration_samples
    # Drawn on the CPU from each member's generator, so draws do not depend on the device.
    draws = torch.cat([
        torch.multinomial(rows.reshape(-1, C), K, replacement=True, generator=gen)
        for rows, gen in zip(by_member(p.cpu(), model.members), member_streams(generators, model.members))
    ])
    draws = draws.to(p.device).view(B, 1, Q, K, 1)
    g_k = g.gather(-2, draws.expand(-1, g.shape[1], -1, -1, g.shape[-1]))  # (B, H, Q, K, dh)
    state.baseline = posterior(a, g_k @ u.transpose(-1, -2), spec.beta, spec.prior_power, state.read_mask).mean(-2)


@torch.no_grad()
def record_probe(a: torch.Tensor, state: CreditState) -> None:
    """``probe_answer_gain``: how many nats the probe raises the credit prior's
    log mass on the answer keys, against the prior without it (``softmax(tau
    log a)``), per member and query over rows that have answer keys. Positive
    means the uncertain keys the probe examines include the answer."""
    if state.relevant is None:
        return
    spec = state.spec
    log_prior = spec.prior_power * a.clamp_min(1e-30).log()
    if state.read_mask is not None:
        log_prior = log_prior.masked_fill(~state.read_mask, float("-inf"))
    rel = state.relevant[:, None].expand_as(a)

    def answer_log_mass(logits: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(torch.log_softmax(logits, -1).masked_fill(~rel, float("-inf")), -1)

    gain = answer_log_mass(log_prior + state.probe) - answer_log_mass(log_prior)
    has = rel.any(-1) & torch.isfinite(gain)
    w = by_member(has.to(a.dtype), state.members)
    x = by_member(gain.nan_to_num(0.0, posinf=0.0, neginf=0.0), state.members)
    state.telemetry["probe_answer_gain_by_query"] = (x * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp_min(1)


def probe_keys(
    attn: torch.Tensor, top: int, sample: int, generators: Sequence[torch.Generator] | None, members: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys to evaluate counterfactually: the ``top`` most attended, plus ``sample``
    drawn uniformly from the rest. Returns indices (B, H, Q, top + sample) and
    log importance weights, so ``sum_k w_k a_k p_k`` is unbiased for the full
    mixture likelihood ``sum_j a_j p_j``."""
    T = attn.shape[-1]
    if top + sample > T:
        # The sample would refill from the top keys and count them twice.
        raise ValueError(f"{top} top plus {sample} sampled keys exceed the context's {T}")
    top_idx = attn.topk(top, dim=-1).indices
    shape = (attn.shape[0] // members, *attn.shape[1:])
    # CPU draws from each member's stream, as in fill_calibration.
    noise = torch.cat([torch.rand(shape, generator=g) for g in member_streams(generators, members)]).to(attn.device)
    noise.scatter_(-1, top_idx, 2.0)  # top keys sort last, so the sample excludes them
    rand_idx = noise.argsort(-1)[..., :sample]
    keys = torch.cat([top_idx, rand_idx], -1)
    log_w = torch.zeros(keys.shape, dtype=attn.dtype, device=attn.device)
    log_w[..., top:] = math.log((T - top) / sample)
    return keys, log_w


LOCK_TARGETS = ("decoy", "last")


def lock_loss(fwd: Forward, batch: Batch, target: str, mass_cap: float) -> torch.Tensor:
    """``(log mass - log mass_cap)^2`` (each member's mean, summed over members)
    on every head's retrieval attention on a worse key, to start the ratchet test from a head that already reads it.
    The loss is two-sided, so each row is held at ``mass_cap`` and the other keys
    sit a controlled log-odds below the locked one, about
    log(cap (T - 1) / (1 - cap)) when they are even. A one-sided pull (``-log
    mass``, or a hinge that only stops at the cap) lets momentum saturate the
    softmax until every gradient through it underflows, which is a dead zone,
    not the ratchet.

    ``decoy``: the similar-looking key whose value is right only decoy_match of
    the time. Its cue resembles the answer's, so holding it also lifts the
    answer key. ``last``: the last position, which shares nothing with the
    answer key and is right local_shortcut of the time.
    """
    # A plain softmax of the scores: the same gradient as the exact rule, but it
    # bypasses CreditSoftmax, so the lock never enters the advantages the
    # backward records (telemetry, and the scout's regression target).
    return lock_loss_on(torch.log_softmax(fwd.scores, dim=-1), batch, target, mass_cap, fwd.members)


def lock_loss_on(
    log_attn: torch.Tensor, batch: Batch, target: str, mass_cap: float, members: int
) -> torch.Tensor:
    """``lock_loss`` on any distribution over keys, (B, H, Q, T) log-probabilities."""
    retrieve = batch.task == TASKS.index("retrieve")
    if target == "decoy":
        if not batch.decoy.any():
            raise ValueError("a decoy lock needs a task with decoys")
        mask = batch.decoy[:, None, retrieve]
    elif target == "last":
        mask = torch.zeros(log_attn.shape[-1], dtype=torch.bool, device=log_attn.device)
        mask[-1] = True
    else:
        raise ValueError(f"lock target must be one of {LOCK_TARGETS}, not {target!r}")
    if not 0.0 < mass_cap <= 1.0:
        raise ValueError("mass_cap must be in (0, 1]")
    log_mass = torch.logsumexp(log_attn[:, :, retrieve].masked_fill(~mask, float("-inf")), -1)
    err = (log_mass - math.log(mass_cap)).square()
    return member_means(err, members).sum()


def credit_loss(
    model: CreditSim, batch: Batch, spec: CreditSpec, generators: Sequence[torch.Generator] | None = None,
    aux_credit: bool = True,
) -> tuple[torch.Tensor, Forward, CreditState]:
    """Training loss under a credit rule: each member's mean loss, summed over
    members, so every member gets the gradient it would get alone. The backward
    of the returned loss applies the rule. ``generators``: one stream per member.
    ``aux_credit=False`` leaves out the credit that auxiliary modules put on
    attention (a sparse router's chunk credit, the mixture scout's
    distillation), as the lock phase leaves out the credit rule; the modules
    themselves still train."""
    E = model.members
    state = CreditState(spec=spec, tokens=batch.n_tokens // E, members=E, relevant=batch.relevant, task=batch.task)
    fwd = model(batch, spec, state)
    C = fwd.logits.shape[-1]
    ce = F.cross_entropy(fwd.logits.reshape(-1, C), batch.targets.reshape(-1), reduction="none")
    loss = member_means(ce, E).sum()
    if model.router is not None:
        loss = loss + model.router.loss(model, fwd, batch, state, credit=aux_credit)
    if model.mixture is not None:
        mix, post = mixture_terms(state.mix_log_prior, state.mix_loglik, batch.targets, E)
        record_mixture(state.mix_log_prior.detach(), post, batch.relevant, state)
        target = post if spec.mix_target == "posterior" else state.mix_log_prior.detach().exp()
        loss = loss + mix
        if aux_credit:
            loss = loss + spec.mix_distill * distill_loss(fwd.scores, target, E)
    if spec.needs_label_advantages:
        fill_calibration(model, fwd, state, generators)
    if spec.attn_supervision > 0:
        # Oracle control: head 0 is told where the retrieval answer is. It
        # separates a search failure from a capacity limit, and bounds what a
        # credit rule can reach on retrieval. Other tasks are left unsupervised.
        retrieve = batch.task == TASKS.index("retrieve")
        mass = (fwd.attn[:, 0, retrieve] * batch.relevant[:, retrieve]).sum(-1)
        loss = loss + spec.attn_supervision * member_means(-mass.clamp_min(1e-30).log(), E).sum()
    if spec.marg_weight > 0:
        log_a = fwd.attn.clamp_min(1e-30).log()
        if spec.marg_sample:
            keys, log_w = probe_keys(fwd.attn.detach(), spec.marg_top, spec.marg_sample, generators, E)
            log_a = log_a.gather(-1, keys) + log_w
        else:
            keys = None
        mode = "credit" if spec.marg_scores_only else "full"
        logp = model.counterfactual_logp(fwd, batch.targets, mode, keys=keys)
        marg = member_means(-torch.logsumexp(log_a + logp, dim=-1), E).sum()
        loss = loss + spec.marg_weight * marg
    if spec.eval_weight > 0:
        loss = loss + evaluator_terms(model, fwd, batch, state, generators, aux_credit)
    return loss, fwd, state


def evaluator_terms(
    model: CreditSim, fwd: Forward, batch: Batch, state: CreditState,
    generators: Sequence[torch.Generator] | None, aux_credit: bool,
) -> torch.Tensor:
    """The belief-independent evaluator and, with ``aux_credit``, the
    restricted mixture on the scores (credit.py, ``eval_*``)."""
    spec, E = state.spec, model.members
    keys, _ = probe_keys(fwd.attn.detach(), spec.eval_top, spec.eval_sample, generators, E)
    ll = model.counterfactual_logp(fwd, batch.targets, "evaluator", keys=keys)  # (B, H, Q, K)
    loss = spec.eval_weight * member_means(-ll, E).sum()  # equal weight on every candidate
    record_evaluator(fwd, batch, keys, ll.detach(), state)
    if aux_credit and spec.eval_mix > 0:
        log_prior = torch.log_softmax(fwd.scores.gather(-1, keys), -1)
        mix = -torch.logsumexp(log_prior + ll.detach(), -1)
        loss = loss + spec.eval_mix * member_means(mix, E).sum()
    return loss


@torch.no_grad()
def record_evaluator(fwd: Forward, batch: Batch, keys: torch.Tensor, ll: torch.Tensor, state: CreditState) -> None:
    """Per member and query, over rows that have answer keys:

    * ``eval_answer_gain``: over every (head, answer key) the evaluator read,
      the label's log-likelihood from reading that key alone minus the soft
      read's. Near zero means the evaluator cannot tell the answer from the
      current read; a lock leaves it there.
    * ``eval_answer_recall``: the fraction of (head, row) candidate sets that
      hold an answer key.
    """
    E = state.members
    rel = batch.relevant[:, None].expand(-1, keys.shape[1], -1, -1).gather(-1, keys)  # (B, H, Q, K)
    soft = torch.log_softmax(fwd.logits.detach(), -1).gather(-1, batch.targets[..., None])[..., 0]  # (B, Q)
    w = rel.to(soft.dtype)
    gain = ((ll - soft[:, None, :, None]) * w).sum(dim=(1, 3))  # (B, Q)
    n = by_member(w.sum(dim=(1, 3)), E)
    state.telemetry["eval_answer_gain_by_query"] = by_member(gain, E).sum(1) / n.sum(1).clamp_min(1)
    rows = by_member(batch.relevant.any(-1).to(soft.dtype), E)  # (E, B/E, Q)
    hit = by_member(rel.any(-1).to(soft.dtype).mean(1), E)  # (E, B/E, Q)
    state.telemetry["eval_answer_recall_by_query"] = (hit * rows).sum(1) / rows.sum(1).clamp_min(1)
