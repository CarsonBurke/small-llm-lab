"""Proxy task for the latent JEPA reasoner: running-sum traces over two-digit
terms, plus a fixed random bigram "general" language on a disjoint token range.

Prompt (fixed length): ``BOS a1 + a2 + ... + an =``. Completion:
``THINK`` then segments ``s + a_i + ... + a_j = s' ;`` (the first segment opens
with ``a1`` itself), ``END_THINK ANSWER s END_ANSWER EOS``. A partial sum is
written after every ``write_every`` added terms and after the last term; between
them the running sum is never written, which is the silent computation the
latent can carry. The verifier parses the answer span structurally.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

DIGITS = 10
PLUS, EQ, SEMI = 10, 11, 12
THINK, END_THINK, ANSWER, END_ANSWER = 13, 14, 15, 16
BOS, EOS, PAD = 17, 18, 19
GENERAL = 20  # first general-language token
NAMES = {PLUS: "+", EQ: "=", SEMI: ";", THINK: "<think>", END_THINK: "</think>", ANSWER: "<answer>",
         END_ANSWER: "</answer>", BOS: "<bos>", EOS: "<eos>", PAD: "<pad>"}
SCHEMA = "latent_jepa_sum_task_v1"


@dataclass(frozen=True)
class SumTask:
    terms: int = 12
    write_every: int = 4
    vocab: int = 256
    # Held-out problems: a deterministic hash bucket, so train and bench never
    # share a problem identity (the term tuple).
    heldout_modulus: int = 64

    def __post_init__(self):
        if self.terms < 2 or self.write_every < 1:
            raise ValueError("need at least two terms and a positive stride")
        if self.vocab <= GENERAL:
            raise ValueError(f"vocab must exceed the {GENERAL} task tokens")

    @property
    def prompt_length(self) -> int:
        return 1 + 2 * self.terms + (self.terms - 1) + 1

    @property
    def max_completion(self) -> int:
        """Longest reference completion: every term and partial at full width."""
        worst = self.completion([99] * self.terms)
        return len(worst)

    @property
    def seq_len(self) -> int:
        return self.prompt_length + self.max_completion

    @property
    def written_partials(self) -> int:
        return sum(1 for i in range(1, self.terms) if i % self.write_every == 0 or i == self.terms - 1)

    def contract(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    # -- problems ---------------------------------------------------------
    def is_heldout(self, numbers: Tensor) -> Tensor:
        weights = torch.tensor([(1_000_003 * (i + 1)) % 2_147_483_647 for i in range(self.terms)],
                               dtype=torch.long, device=numbers.device)
        mixed = (numbers.long() * weights).sum(-1)
        mixed = (mixed ^ (mixed >> 7)) * 2_654_435_761
        return (mixed >> 11) % self.heldout_modulus == 0

    def sample(self, batch: int, generator: torch.Generator, *, heldout: bool = False) -> Tensor:
        """(batch, terms) two-digit terms from one side of the split."""
        rows, have = [], 0
        while have < batch:
            draw = torch.randint(10, 100, (max(2 * (batch - have), 64), self.terms), generator=generator,
                                 device=generator.device)
            keep = draw[self.is_heldout(draw) == heldout]
            rows.append(keep)
            have += len(keep)
        return torch.cat(rows)[:batch]

    # -- token layout -----------------------------------------------------
    def prompt(self, values: list[int]) -> list[int]:
        out = [BOS]
        for i, v in enumerate(values):
            if i:
                out.append(PLUS)
            out += _digits(v)
        return out + [EQ]

    def completion(self, values: list[int]) -> list[int]:
        out = [THINK]
        total, open_segment = values[0], False
        for i, v in enumerate(values[1:], start=1):
            if not open_segment:
                out += _digits(total)
                open_segment = True
            out += [PLUS] + _digits(v)
            total += v
            if i % self.write_every == 0 or i == len(values) - 1:
                out += [EQ] + _digits(total) + [SEMI]
                open_segment = False
        return out + [END_THINK, ANSWER] + _digits(total) + [END_ANSWER, EOS]

    def traces(self, numbers: Tensor) -> tuple[Tensor, Tensor]:
        """(B, seq_len) prompt + reference completion, PAD after EOS, and the
        (B, seq_len) validity mask (through EOS)."""
        out = torch.full((numbers.shape[0], self.seq_len), PAD, dtype=torch.long)
        for r, values in enumerate(numbers.tolist()):
            row = self.prompt(values) + self.completion(values)
            out[r, : len(row)] = torch.tensor(row)
        return out, out != PAD

    def prompts(self, numbers: Tensor) -> Tensor:
        return torch.stack([torch.tensor(self.prompt(v)) for v in numbers.tolist()])

    def build(self, numbers: Tensor) -> tuple[Tensor, Tensor]:
        """Vectorized ``traces`` on ``numbers``' device: every row shares one
        item layout (fixed tokens and numbers); only number widths vary, so
        each item's offset is a cumulative sum of widths and one scatter
        writes all digits."""
        batch, device = numbers.shape[0], numbers.device
        totals = numbers.long().cumsum(-1)
        items: list[int | Tensor] = [BOS]
        for i in range(self.terms):
            items += ([PLUS] if i else []) + [numbers[:, i].long()]
        items += [EQ, THINK]
        open_segment = False
        for i in range(1, self.terms):
            if not open_segment:
                items.append(totals[:, i - 1])
                open_segment = True
            items += [PLUS, numbers[:, i].long()]
            if i % self.write_every == 0 or i == self.terms - 1:
                items += [EQ, totals[:, i], SEMI]
                open_segment = False
        items += [END_THINK, ANSWER, totals[:, -1], END_ANSWER, EOS]
        values = torch.stack([v if isinstance(v, Tensor) else torch.full((batch,), v, device=device)
                              for v in items], 1)  # (B, I)
        is_number = torch.tensor([isinstance(v, Tensor) for v in items], device=device)
        width = torch.where(is_number, 1 + (values >= 10).long() + (values >= 100).long()
                            + (values >= 1000).long(), torch.ones_like(values))
        offset = width.cumsum(-1) - width
        j = torch.arange(4, device=device)
        power = 10 ** (width[..., None] - 1 - j).clamp(min=0)
        token = torch.where(is_number[None, :, None], (values[..., None] // power) % 10, values[..., None])
        keep = j < width[..., None]
        position = torch.where(keep, offset[..., None] + j, self.seq_len)
        out = torch.full((batch, self.seq_len + 1), PAD, dtype=torch.long, device=device)
        out.scatter_(1, position.reshape(batch, -1), token.reshape(batch, -1))
        out = out[:, :-1]
        return out, out != PAD

    # -- grading ----------------------------------------------------------
    def parse_answer(self, completion: list[int]) -> int | None:
        """The answer span's value, or None if the completion is malformed: the
        text before the first EOS must end in END_ANSWER and hold exactly one
        ANSWER followed by a non-empty digit string."""
        if EOS not in completion:
            return None
        row = completion[: completion.index(EOS)]
        if row.count(ANSWER) != 1 or row[-1:] != [END_ANSWER]:
            return None
        span = row[row.index(ANSWER) + 1 : -1]
        if not span or any(t >= DIGITS for t in span):
            return None
        return int("".join(map(str, span)))

    def grade(self, completions: Tensor, numbers: Tensor) -> Tensor:
        answers = [self.parse_answer(row) for row in completions.tolist()]
        sums = numbers.sum(-1).tolist()
        return torch.tensor([float(a is not None and a == s) for a, s in zip(answers, sums)])

    def partial_accuracy(self, completions: Tensor, numbers: Tensor) -> Tensor:
        """(B, written_partials): whether the k-th written partial sum in the
        think span equals the true sum of the terms opened at that EQ."""
        sums = numbers.cumsum(-1).tolist()
        out = torch.zeros(len(sums), self.written_partials)
        for r, (row, total) in enumerate(zip(completions.tolist(), sums)):
            opened, seen, j = 0, 0, 0
            while j < len(row) and seen < self.written_partials:
                token = row[j]
                if token in (END_THINK, EOS):
                    break
                if token == PLUS:
                    opened = min(opened + 1, self.terms - 1)
                elif token == EQ:
                    k = j + 1
                    while k < len(row) and row[k] < DIGITS:
                        k += 1
                    if k > j + 1:
                        out[r, seen] = float(int("".join(map(str, row[j + 1 : k]))) == total[opened])
                        seen += 1
                    j = k
                    continue
                j += 1
        return out


def _digits(value: int) -> list[int]:
    return [int(c) for c in str(value)]


def render(tokens: list[int]) -> str:
    """Readable text."""
    out, prev_digit = [], False
    for t in tokens:
        if t == PAD:
            break
        if t < DIGITS:
            out.append(("" if prev_digit else " ") + str(t))
            prev_digit = True
        else:
            out.append(" " + NAMES.get(t, f"g{t - GENERAL}"))
            prev_digit = False
        if t == EOS:
            break
    return "".join(out).strip()


class GeneralLanguage:
    """A fixed random sparse bigram over the general tokens: each token has
    ``branching`` successors with Dirichlet(1) weights, so sequences are partly
    predictable and multimodal at every step."""

    def __init__(self, task: SumTask, seed: int = 0, branching: int = 4):
        g = torch.Generator().manual_seed(seed)
        n = task.vocab - GENERAL
        self.successors = torch.stack([torch.randperm(n, generator=g)[:branching] for _ in range(n)]) + GENERAL
        # Dirichlet(1) weights from normalized exponentials, on the seeded stream.
        weights = -torch.log(torch.rand(n, branching, generator=g))
        self.weights = weights / weights.sum(-1, keepdim=True)
        self.n = n

    def to(self, device) -> "GeneralLanguage":
        self.successors, self.weights = self.successors.to(device), self.weights.to(device)
        return self

    def sample(self, batch: int, length: int, generator: torch.Generator) -> Tensor:
        """(batch, length) on the language's device (inverse-CDF draws)."""
        device = self.successors.device
        cdf = self.weights.cumsum(-1)
        u = torch.rand(batch, length, device=device, generator=generator)
        out = torch.empty(batch, length, dtype=torch.long, device=device)
        out[:, 0] = GENERAL + (u[:, 0] * self.n).long().clamp(max=self.n - 1)
        for j in range(1, length):
            prev = out[:, j - 1] - GENERAL
            pick = (u[:, j, None] > cdf[prev]).sum(-1).clamp(max=cdf.shape[1] - 1)
            out[:, j] = self.successors[prev, pick]
        return out


class Corpus:
    """Pretraining batches on ``device``: a ``trace_fraction`` of rows are
    training-split traces (PAD after EOS), the rest full-length
    general-language rows. Returns tokens (B, T), valid (B, T), is_trace (B,)."""

    def __init__(self, task: SumTask, seed: int = 0, trace_fraction: float = 0.5, device="cpu"):
        self.task = task
        self.general = GeneralLanguage(task, seed).to(device)
        self.trace_fraction = trace_fraction
        self.device = torch.device(device)

    def batch(self, batch: int, generator: torch.Generator, *, heldout: bool = False
              ) -> tuple[Tensor, Tensor, Tensor]:
        n_trace = int(round(batch * self.trace_fraction))
        numbers = self.task.sample(n_trace, generator, heldout=heldout)
        tokens, valid = self.task.build(numbers)
        general = self.general.sample(batch - n_trace, self.task.seq_len, generator)
        tokens = torch.cat([tokens, general])
        valid = torch.cat([valid, torch.ones_like(general, dtype=torch.bool)])
        is_trace = torch.arange(batch, device=tokens.device) < n_trace
        return tokens, valid, is_trace

    def batches(self, batch: int, count: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """``count`` training batches generated at once (amortizing the
        sequential bigram sampler): (count, B, T), (count, B, T), (count, B)."""
        n_trace = int(round(batch * self.trace_fraction))
        tokens, valid = self.task.build(self.task.sample(n_trace * count, generator))
        general = self.general.sample((batch - n_trace) * count, self.task.seq_len, generator)
        t = self.task.seq_len
        tokens = torch.cat([tokens.view(count, n_trace, t), general.view(count, -1, t)], 1)
        valid = torch.cat([valid.view(count, n_trace, t),
                           torch.ones(count, batch - n_trace, t, dtype=torch.bool, device=tokens.device)], 1)
        is_trace = (torch.arange(batch, device=tokens.device) < n_trace).expand(count, batch)
        return tokens, valid, is_trace


def corrupt(tokens: Tensor, valid: Tensor, rate: float, generator: torch.Generator) -> Tensor:
    """Counterfactual text: each valid token is replaced, with probability
    ``rate``, by a uniform draw from the task tokens (digits through EOS), so
    a readout trained on its encodings must report what was written rather
    than what a correct trace would hold."""
    swap = (torch.rand(tokens.shape, device=tokens.device, generator=generator) < rate) & valid
    draw = torch.randint(0, PAD, tokens.shape, device=tokens.device, generator=generator)
    return torch.where(swap, draw, tokens)
