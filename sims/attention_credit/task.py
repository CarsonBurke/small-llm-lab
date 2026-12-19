"""Synthetic read tasks with a known Bayes-optimal predictor.

One sequence holds a context of ``context_len`` content tokens and several
queries that read it through attention. Each query is one of three task types,
chosen to exercise the two regimes described in "Stuck in a Loop" (hyperstition.cc,
2026-09-09):

* ``retrieve``: the context contains ``(cue, value)`` pairs and the query is a
  cue. The target is the value after that cue. Exactly one key out of
  ``context_len`` is useful, so at a uniform initialisation it holds 1/T of the
  attention. This is the softmax deadlock: a useful key that starts buried.
* ``local``: the target is a fixed permutation of the last context token. One
  key is useful, and it sits at a fixed position, so it can be found by
  position alone rather than by content matching. With ``local_shortcut`` the
  same position also answers a fraction of the retrieval queries: an easier
  read that a head can commit to before it finds the cue match.
* ``average``: the context contains ``(MARK, value)`` pairs and the target is the
  value of a uniformly random marked pair. The Bayes predictor is their
  histogram, so the correct read is a calibrated spread over several keys and a
  one-hot target says little about which key was right. This is where an
  update that trusts single-token advantages should over-commit.

Every target is replaced, with probability ``label_noise``, by a fresh draw from
the content distribution. Content tokens follow a Zipf law, so frequent tokens
also appear by chance among the distractors and give them a positive advantage
on single tokens that is zero in expectation: the noisy low-attention keys that
the article's NATQ amplified.

Because the generator knows the target distribution ``p_star`` for every
query, the sim reports each task's loss as excess over the Bayes optimum and
can measure soft (``p_star``) against hard (sampled) gradients exactly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import torch

TASKS = ("retrieve", "local", "average")


@dataclass(frozen=True)
class TaskConfig:
    context_len: int = 128
    n_content: int = 32
    n_cues: int = 32
    n_bindings: int = 4
    n_marked: int = 4
    label_noise: float = 0.1
    local_shortcut: float = 0.0
    decoys: bool = False
    decoy_match: float = 0.5
    # 0: filler positions hold content tokens, so the answer token also sits on
    # many keys by chance and single-token evidence cannot tell them apart.
    # >0: filler comes from this many non-target tokens instead, so only the
    # binding (and possibly its decoy) carries the answer: the article's
    # deadlock, where the buried key's advantage is unambiguous.
    filler_vocab: int = 0
    zipf_alpha: float = 1.0
    permutation_seed: int = 0

    def __post_init__(self) -> None:
        pairs = self.n_bindings * (2 if self.decoys else 1) + self.n_marked
        # Pairs occupy even-aligned slots before the last position, which
        # always holds the local task's content token.
        if 2 * pairs > self.context_len - 1:
            raise ValueError(f"{pairs} pairs do not fit in context_len={self.context_len}")
        if self.n_bindings > self.n_cues:
            raise ValueError("each binding needs a distinct cue")
        if not 0.0 <= self.label_noise < 1.0:
            raise ValueError("label_noise must be in [0, 1)")
        if not 0.0 <= self.local_shortcut <= 1.0:
            raise ValueError("local_shortcut must be in [0, 1]")
        if not 0.0 <= self.decoy_match <= 1.0:
            raise ValueError("decoy_match must be in [0, 1]")
        if self.n_bindings < 1 or self.n_marked < 1:
            raise ValueError("every task type needs at least one query")

    def to_dict(self) -> dict:
        return asdict(self)


class Vocab:
    """Input token layout. Targets are always content tokens ``[0, n_content)``."""

    def __init__(self, cfg: TaskConfig):
        self.n_content = cfg.n_content
        self.n_cues = cfg.n_cues
        self.cue0 = cfg.n_content
        # Each cue has a sibling token, used only by decoys.
        self.sibling0 = self.cue0 + cfg.n_cues
        self.mark = self.sibling0 + (cfg.n_cues if cfg.decoys else 0)
        self.local_query = self.mark + 1
        self.bos = self.mark + 2
        self.filler0 = self.mark + 3
        self.size = self.filler0 + cfg.filler_vocab

    def sibling_pairs(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(cue ids, sibling ids) when the vocabulary has siblings."""
        if self.mark == self.sibling0:
            return None
        cues = torch.arange(self.n_cues) + self.cue0
        return cues, cues - self.cue0 + self.sibling0


@dataclass
class Batch:
    tokens: torch.Tensor  # (B, T) context tokens
    prev: torch.Tensor  # (B, T) token before each position, BOS at 0
    queries: torch.Tensor  # (B, Q) query tokens
    targets: torch.Tensor  # (B, Q) sampled content-token targets
    p_star: torch.Tensor  # (B, Q, C) Bayes-optimal target distribution
    clean: torch.Tensor  # (B, Q) noise-free answer: value, permuted token, or histogram mode
    relevant: torch.Tensor  # (B, Q, T) keys that carry the answer
    task: torch.Tensor  # (Q,) index into TASKS, shared across the batch
    decoy: torch.Tensor  # (B, Q, T) decoy value keys, all False without decoys

    @property
    def n_tokens(self) -> int:
        return self.targets.numel()

    @staticmethod
    def fold(batches: "list[Batch]") -> "Batch":
        """Members' batches as one folded batch, member-major (model.py, "Ensembles").
        The query layout ``task`` is shared, so it must agree."""
        if any(not torch.equal(b.task, batches[0].task) for b in batches):
            raise ValueError("folded batches must share their query layout")
        return Batch(**{f.name: batches[0].task if f.name == "task" else torch.cat([getattr(b, f.name) for b in batches])
                        for f in fields(Batch)})

    def to(self, device: torch.device | str) -> "Batch":
        """The same batch on ``device``. Batches are always drawn on the CPU from
        the run's generators, so a run's data does not depend on its device."""
        return Batch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def zipf_probs(n: int, alpha: float) -> torch.Tensor:
    weights = torch.arange(1, n + 1, dtype=torch.float64).pow(-alpha)
    return (weights / weights.sum()).to(torch.get_default_dtype())


def query_tasks(cfg: TaskConfig) -> torch.Tensor:
    return torch.tensor(
        [TASKS.index("retrieve")] * cfg.n_bindings + [TASKS.index("average"), TASKS.index("local")]
    )


def bayes_loss(batch: Batch) -> torch.Tensor:
    """Entropy of ``p_star`` per query, (B, Q): the lowest achievable expected CE."""
    p = batch.p_star
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


class TaskSampler:
    """Draws independent batches. Data is unlimited, so train and eval share a distribution."""

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg
        self.vocab = Vocab(cfg)
        self.unigram = zipf_probs(cfg.n_content, cfg.zipf_alpha)
        perm_gen = torch.Generator().manual_seed(cfg.permutation_seed)
        self.local_perm = torch.randperm(cfg.n_content, generator=perm_gen)
        self.task = query_tasks(cfg)

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        cfg, voc = self.cfg, self.vocab
        B, T, C = batch_size, cfg.context_len, cfg.n_content
        nb, nm = cfg.n_bindings, cfg.n_marked
        Q = nb + 2
        rows = torch.arange(B)[:, None]

        def content(*shape: int) -> torch.Tensor:
            n = math.prod(shape)
            return torch.multinomial(self.unigram, n, replacement=True, generator=generator).view(*shape)

        if cfg.filler_vocab:
            tokens = torch.randint(cfg.filler_vocab, (B, T), generator=generator) + voc.filler0
            # The last position always holds content: it is the local task's key.
            tokens[:, T - 1] = content(B)
        else:
            tokens = content(B, T)

        # Pair slots start at even positions in [0, T - 2), so a pair never
        # covers the last position.
        n_slots = (T - 1) // 2
        nd = nb if cfg.decoys else 0
        # The k smallest of uniform draws, in order: a uniform k-subset (argsort's first k, at a fraction of the cost).
        slots = torch.rand(B, n_slots, generator=generator).topk(nb + nm + nd, largest=False).indices * 2
        bind_pos, mark_pos, decoy_pos = slots[:, :nb], slots[:, nb : nb + nm], slots[:, nb + nm :]

        cues = torch.rand(B, cfg.n_cues, generator=generator).topk(nb, largest=False).indices + voc.cue0
        bind_values = content(B, nb)
        # A shortcut read: with probability local_shortcut a binding's value is
        # a copy of the last context token, so attending to that fixed position
        # answers part of the retrieval queries. The binding key still carries
        # the answer every time, so the Bayes predictor is unchanged.
        copy_last = torch.rand(B, nb, generator=generator) < cfg.local_shortcut
        bind_values = torch.where(copy_last, tokens[:, T - 1 : T].expand(B, nb), bind_values)
        mark_values = content(B, nm)
        if nd:
            # A decoy is the binding's sibling cue followed by a value that
            # equals the answer with probability decoy_match. The model's
            # frozen embeddings make siblings resemble their cues, so the decoy
            # is a similar-looking key that is correlated with the answer but
            # never better than the binding itself: a calibrated reader drops it.
            match = torch.rand(B, nb, generator=generator) < cfg.decoy_match
            decoy_values = torch.where(match, bind_values, content(B, nb))
            tokens[rows, decoy_pos] = cues - voc.cue0 + voc.sibling0
            tokens[rows, decoy_pos + 1] = decoy_values
        tokens[rows, bind_pos] = cues
        tokens[rows, bind_pos + 1] = bind_values
        tokens[rows, mark_pos] = voc.mark
        tokens[rows, mark_pos + 1] = mark_values

        prev = torch.cat([torch.full((B, 1), voc.bos), tokens[:, :-1]], dim=1)

        queries = torch.cat(
            [cues, torch.full((B, 1), voc.mark), torch.full((B, 1), voc.local_query)], dim=1
        )

        relevant = torch.zeros(B, Q, T, dtype=torch.bool)
        relevant[rows, torch.arange(nb)[None, :], bind_pos + 1] = True
        relevant[rows[:, :1].expand(B, nm), torch.full((B, nm), nb), mark_pos + 1] = True
        relevant[:, nb + 1, T - 1] = True
        decoy = torch.zeros(B, Q, T, dtype=torch.bool)
        if nd:
            decoy[rows, torch.arange(nb)[None, :], decoy_pos + 1] = True

        clean_dist = torch.zeros(B, Q, C)
        clean_dist[rows, torch.arange(nb)[None, :], bind_values] = 1.0
        clean_dist[:, nb].scatter_add_(1, mark_values, torch.full((B, nm), 1.0 / nm))
        local_answer = self.local_perm[tokens[:, T - 1]]
        clean_dist[torch.arange(B), nb + 1, local_answer] = 1.0

        eta = cfg.label_noise
        p_star = (1.0 - eta) * clean_dist + eta * self.unigram

        clean_draw = torch.multinomial(clean_dist.view(B * Q, C), 1, generator=generator).view(B, Q)
        noise_draw = content(B, Q)
        is_noise = torch.rand(B, Q, generator=generator) < eta
        targets = torch.where(is_noise, noise_draw, clean_draw)

        return Batch(
            tokens=tokens,
            prev=prev,
            queries=queries,
            targets=targets,
            p_star=p_star,
            clean=clean_dist.argmax(-1),
            relevant=relevant,
            task=self.task,
            decoy=decoy,
        )
