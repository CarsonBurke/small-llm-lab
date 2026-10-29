"""Hindsight goal-conditioned critic for the latent actor.

C reads the latent history (prompt latents, then the actor's completion
latents) and predicts the answer the *current* policy will reach from there:
p_C(answer | z_<=p) at every sequence position p. Labels are hindsight: each
rollout labels all of its positions with the answer it actually produced
(decoded and parsed; unparseable is the null answer). No reference traces.

The answer head is autoregressive over an ``AnswerCodec``'s symbols (an
alphabet, END, and a null answer: ten digits for SumTask, bytes for DeepMind
answers), so p_C(a*) for the true answer a* is the privileged query.
Only the critic ever sees a*; the actor gets d p_C(a* | sg(z_<t), z_t) /
d z_t, the pathwise surrogate action gradient. This has the direction of
the log-probability gradient when p_C(a*) > 0, but a different magnitude.
``diagonal`` computes the local action derivative: output p's gradient reaches only
its own input z_p, not the history, so there is no backprop through time.

The trunk is initialized from the latent model's predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from .model import LatentConfig, LatentModel, Transformer, padded_layout
from .telemetry import to_device

IGNORE = -1


@dataclass(frozen=True)
class AnswerCodec:
    """Answers as ``length`` symbols at most from an ``alphabet``, then END;
    or the null answer (unparseable, or longer than ``length``) alone."""

    name: str
    alphabet: int
    length: int

    @property
    def end(self) -> int:
        return self.alphabet

    @property
    def null(self) -> int:
        return self.alphabet + 1

    @property
    def symbols(self) -> int:
        return self.alphabet + 2

    @property
    def slots(self) -> int:
        return self.length + 1

    def encode(self, answers: Sequence[Sequence[int] | None], device=None) -> Tensor:
        """(N, slots): symbols then END, or the null answer alone; IGNORE
        after the terminator."""
        out = torch.full((len(answers), self.slots), IGNORE, dtype=torch.long)
        for i, a in enumerate(answers):
            if a is None or len(a) > self.length:
                out[i, 0] = self.null
            else:
                if any(not 0 <= s < self.alphabet for s in a):
                    raise ValueError(f"{self.name} answer symbol outside the alphabet")
                out[i, : len(a)] = torch.tensor(list(a), dtype=torch.long)
                out[i, len(a)] = self.end
        return to_device(out, device)


DIGITS = AnswerCodec("digits", 10, 4)  # SumTask: non-negative integers
BYTES = AnswerCodec("bytes", 256, 32)  # DeepMind: the UTF-8 answer span
CODECS = {c.name: c for c in (DIGITS, BYTES)}
# The digit codec's symbols, as SumTask code and tests name them.
ANSWER_DIGITS, END, NULL_ANSWER, SYMBOLS, SLOTS = DIGITS.length, DIGITS.end, DIGITS.null, DIGITS.symbols, DIGITS.slots


def answer_symbols(values: list[int | None], device=None) -> Tensor:
    """SumTask answers (non-negative integers or None) under ``DIGITS``."""
    return DIGITS.encode([None if v is None else [int(c) for c in str(v)] for v in values], device)


def byte_answer_symbols(values: list[str | None], device=None) -> Tensor:
    """Answer strings (or None) under ``BYTES``."""
    return BYTES.encode([None if v is None else list(v.encode("utf-8")) for v in values], device)


def answer_grammar(codec: AnswerCodec, device=None) -> Tensor:
    """Logit mask for every event accepted by ``AnswerCodec.encode``.

    Empty answers are END at slot zero; NULL is a distinct event. Every
    alphabet sequence terminates by the last slot, so the event mass is one.
    """
    allowed = torch.zeros(codec.slots, codec.symbols, dtype=torch.bool, device=device)
    allowed[:-1, :codec.end + 1] = True
    allowed[0, codec.null] = True
    allowed[-1, codec.end] = True
    return torch.where(allowed, 0.0, float("-inf"))


def event_support_reason(symbols: Sequence[int], allowed: Sequence[Sequence[bool]]) -> str | None:
    """Check a named event against the actual loaded critic's grammar.

    ``allowed`` is one cached CPU copy of the grammar's finite entries. This
    also handles saved historical critics whose grammar predates empty answers.
    """
    if len(symbols) != len(allowed) or not any(s != IGNORE for s in symbols):
        return "critic_grammar_unsupported"
    for symbol, row in zip(symbols, allowed):
        if symbol != IGNORE and (not 0 <= symbol < len(row) or not row[symbol]):
            return "critic_grammar_unsupported"
    return None


class Critic(nn.Module):
    def __init__(self, cfg: LatentConfig, hidden: int = 256, codec: AnswerCodec = DIGITS):
        super().__init__()
        d = cfg.dim
        self.codec = codec
        slots, symbols = codec.slots, codec.symbols
        self.inp = nn.Linear(cfg.latent_dim, d)
        self.trunk = Transformer(d, cfg.heads, cfg.predictor_layers, cfg.max_len)
        self.slot = nn.Parameter(torch.randn(slots, d) * 0.02)
        # Previous-symbol embeddings, one table per slot: slot j's symbol s
        # is row j * symbols + s.
        self.prev = nn.Embedding(slots * symbols, d)
        nn.init.normal_(self.prev.weight, std=0.02)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, symbols))
        self.register_buffer("grammar", answer_grammar(codec))

    @classmethod
    def from_latent(cls, model: LatentModel, hidden: int = 256, codec: AnswerCodec = DIGITS) -> "Critic":
        critic = cls(model.cfg, hidden, codec).to(next(model.parameters()).device)
        critic.inp.load_state_dict(model.predictor_in.state_dict())
        critic.trunk.load_state_dict(model.predictor.state_dict())
        return critic

    def forward(self, z: Tensor, key_valid: Tensor | None = None) -> Tensor:
        """(B, T, k) latents -> (B, T, d) features; output p sees z_<=p.
        ``key_valid`` (B, T): left-padded rows' real positions
        (``padded_layout``)."""
        if key_valid is None:
            return self.trunk(self.inp(z))
        positions, mask = padded_layout(key_valid, self.trunk.pos.shape[0])
        return self.trunk(self.inp(z), positions=positions, mask=mask)

    def log_prob(self, h: Tensor, answers: Tensor) -> Tensor:
        """log p_C(answer | h): h (..., d), answers (..., SLOTS) broadcastable
        to h's leading shape. Returns (...)."""
        slots, symbols = self.codec.slots, self.codec.symbols
        lead = torch.broadcast_shapes(h.shape[:-1], answers.shape[:-1])
        h, answers = h.expand(*lead, h.shape[-1]), answers.expand(*lead, slots)
        live = answers != IGNORE
        sym = answers.clamp(min=0)
        index = torch.arange(slots, device=h.device) * symbols + sym
        emb = self.prev(index) * live[..., None]
        before = emb.cumsum(-2) - emb  # slot i sees symbols of slots < i
        logits = self.head(h[..., None, :] + self.slot + before).float() + self.grammar
        logp = logits.log_softmax(-1).gather(-1, sym[..., None])[..., 0]
        return torch.where(live, logp, 0.0).sum(-1)

    def diagonal(self, z_fixed: Tensor, z_live: Tensor, key_valid: Tensor | None = None) -> Tensor:
        """Features whose output p depends on z_live[:, p] and on z_fixed[:, <p]
        (no gradient). With z_live == z_fixed the values equal ``forward``
        (with the same ``key_valid``)."""
        trunk = self.trunk
        b, t = z_live.shape[:2]
        if key_valid is None:
            pos, mask = trunk.pos[:t], None
            strict = torch.ones(t, t, dtype=torch.bool, device=z_live.device).tril(-1)
        else:
            positions, mask = padded_layout(key_valid, trunk.pos.shape[0])
            pos = trunk.pos[positions]
            # Earlier real keys; a padded query sees only its own key.
            strict = mask & ~torch.eye(t, dtype=torch.bool, device=z_live.device)
        with torch.no_grad():
            fixed = self.inp(z_fixed) + pos
        x = self.inp(z_live) + pos
        for block in trunk.blocks:
            b, _, d = x.shape
            heads = block.heads
            scale = (d // heads) ** -0.5

            def split(y):
                return y.view(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4)

            with torch.no_grad():
                _, kf, vf = split(block.qkv(block.norm1(fixed)))
                next_fixed = block(fixed, mask=mask)
            q, k, v = split(block.qkv(block.norm1(x)))
            off = (q @ kf.transpose(-1, -2)) * scale
            off = off.masked_fill(~strict, float("-inf"))
            own = (q * k).sum(-1, keepdim=True) * scale
            att = torch.cat([off, own], -1).softmax(-1, dtype=torch.promote_types(q.dtype, torch.float32)).to(q.dtype)
            out = att[..., :t] @ vf + att[..., t:] * v
            x = x + block.proj(out.transpose(1, 2).reshape(b, t, d))
            x = x + block.mlp(block.norm2(x))
            fixed = next_fixed
        return trunk.norm(x)


def sequence(prompt_latents: Tensor, prompt_valid: Tensor, latents: Tensor,
             valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Critic input [prompt, completion] (prompts left-padded, ending at
    column P - 1), its real keys, and the mask of scored positions: the
    prompt's last position (the value before any action) and every valid
    completion latent. Completion slots after a row's end count as keys but
    only ever precede unscored queries."""
    z = torch.cat([prompt_latents.float(), latents.float()], 1)
    plen = prompt_latents.shape[1]
    key_valid = torch.cat([prompt_valid, torch.ones_like(valid)], 1)
    scored = torch.zeros(z.shape[:2], dtype=torch.bool, device=z.device)
    scored[:, plen - 1] = True
    scored[:, plen:] = valid
    return z, key_valid, scored


def critic_loss(critic: Critic, z: Tensor, key_valid: Tensor, scored: Tensor, reached: Tensor) -> Tensor:
    # The answer head runs on scored positions only (prompt positions but the
    # last are most of the sequence on text episodes).
    rows = scored.nonzero()[:, 0]
    return -critic.log_prob(critic(z, key_valid)[scored], reached[rows]).mean()

