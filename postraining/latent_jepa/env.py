"""RL environments for the latent actor (stages 4 and 5): where prompts come
from, the policy's free runs, hindsight answer labels, the directional
test's roles and wrong answers, and the bench.

``SumEnv`` is the synthetic running-sum task (``task.py``); ``TextEnv`` the
DeepMind Mathematics episodes of a text corpus (``text.py``), graded by exact
match of the answer span. ``gate.py`` and ``rl.py`` see a free run only as
``Rollout`` and a batch of prompts only as the environment's own handle
(SumTask term tensors, ``Episodes``).

``load_pretrained`` rebuilds a pretraining checkpoint and the environment of
its data contract, refusing a corpus whose contract differs from the one the
checkpoint was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .bench import latent_bench, panel
from .critic import BYTES, DIGITS, AnswerCodec, sequence
from .marginal import AnswerLattice, LatticeBuilder
from .model import (LatentConfig, LatentModel, TokenLM, compress_thought_positions, own_thought_positions, padded_layout, rollout,
                    workspace_keep, workspace_positions)
from .runs import load_parent
from .task import ANSWER, END_ANSWER, END_THINK, EOS, EQ, PLUS, Corpus, SumTask
from .text import (Episodes, TextCorpus, episode_rollout, text_latent_bench, text_token_bench, think_columns,
                   token_episode_rollout)


@dataclass
class Rollout:
    """A latent free run, rows prompt-major (``group`` per prompt). Prompts
    are left-padded and end at column P - 1; ``prompt_valid`` marks their
    real positions (all of them for fixed-length prompts)."""

    prompts: Any  # the environment's handle of the B / group prompts
    prompt_latents: Tensor  # (B, P, k)
    prompt_valid: Tensor  # (B, P)
    latents: Tensor  # (B, A, k) completion latents mu + s * eps
    means: Tensor
    noise: Tensor
    tokens: Tensor  # (B, A) decoded completion
    valid: Tensor
    rewards: Tensor
    answers: list  # each row's parsed answer, None if unparseable
    group: int
    region: Tensor  # (B, A) slots the actor may be credited for under --credit-region think
    # Free thinking slots (``TextEnv`` with ``think``): K latent actions before
    # the answer, drawn into prompt_latents at ``think_columns``.
    think: int = 0
    think_means: Tensor | None = None  # (B, K, k)
    think_noise: Tensor | None = None
    think_positions: int | None = None  # the positions the K thoughts share (``compress_thought_positions``)
    think_window: int | None = None  # a fixed workspace (``model.workspace_keep``), in place of sharing
    # The text prompts' tokens (B, P), left-padded, whose encodings are the
    # forced prompt_latents: ``forced_latents`` recomputes them.
    prompt_tokens: Tensor | None = None
    own_thought_rows: bool = False  # each thought at its own table row (``model.own_thought_positions``)

    def sequence(self) -> tuple[Tensor, Tensor, Tensor]:
        """The critic's (z, key_valid, scored) over [prompt, completion]."""
        return sequence(self.prompt_latents, self.prompt_valid, self.latents, self.valid)

    def forced_latents(self, model, per_group: bool = False) -> Tensor:
        """``prompt_latents`` with every forced latent recomputed by
        ``model``'s encoder from ``prompt_tokens`` (differentiably, when the
        encoder trains), exactly as the free run encoded them: under free
        thinking, the slot-free prompt's encodings around the recorded
        thoughts. Equal to ``prompt_latents`` while the encoder is the
        run's. ``per_group``: encode each group's prompt once and repeat it
        over the group's rows (the same values and gradient, a group's rows
        holding one prompt), for a pass that trains the encoder."""
        if self.prompt_tokens is None:
            raise ValueError("this rollout recorded no prompt tokens")
        tokens, repeat = self.prompt_tokens, 1
        if per_group and self.group > 1:
            tokens, repeat = tokens[:: self.group], self.group
            if not torch.equal(self.prompt_tokens, tokens.repeat_interleave(repeat, 0)):
                raise ValueError("a group's rows hold different prompts")
        if not self.think:
            return model.encode(tokens).float().repeat_interleave(repeat, 0)
        cols = think_columns(tokens.shape[1], self.think)
        plain = model.encode(torch.cat([tokens[:, :cols.start], tokens[:, cols.stop:]], 1)).float()
        plain = plain.repeat_interleave(repeat, 0)
        return torch.cat([plain[:, :cols.start], self.prompt_latents[:, cols], plain[:, cols.start:]], 1)

    def layout(self, key_valid: Tensor, max_len: int) -> tuple[Tensor, Tensor]:
        """(positions, attention mask) of a [prompt, completion] forward's
        ``key_valid`` columns, as the free run laid them out."""
        if not self.think or (self.think_positions in (None, self.think) and self.think_window is None
                              and not self.own_thought_rows):
            return padded_layout(key_valid, max_len)
        positions, mask = padded_layout(key_valid, key_valid.shape[1] + 1)
        cols = think_columns(self.prompt_latents.shape[1], self.think)
        if self.think_window is not None:
            keep = workspace_keep(key_valid.shape[1], cols, self.think_window, key_valid.device)
            return workspace_positions(positions, cols, self.think_window).clamp(min=0, max=max_len - 1), mask & keep
        positions = compress_thought_positions(positions, cols, self.think_positions).clamp(min=0, max=max_len - 1)
        return own_thought_positions(positions, cols, max_len) if self.own_thought_rows else positions, mask

    def shared_columns(self) -> int:
        """How many leading columns of [prompt, completion] every row of a
        group holds identically: the forced prompt, up to the first thought."""
        width = self.prompt_latents.shape[1]
        return think_columns(width, self.think).start if self.think else width

    def action_outputs(self, x: Tensor, first: int = 0) -> Tensor:
        """(B, K + A, ...) the outputs of a teacher-forced [prompt,
        completion][:, :-1] forward (B, P + A - 1, ...) that predict each of
        ``actions``: the one column before each free thought, then every
        completion slot's. Each reads the prompt and earlier actions only.
        ``x`` may omit the forward's first ``first`` columns, none of them
        an output of an action."""
        start = self.prompt_latents.shape[1] - 1 - first
        if not self.think:
            return x[:, start:]
        cols = think_columns(self.prompt_latents.shape[1], self.think)
        return torch.cat([x[:, cols.start - 1 - first : cols.stop - 1 - first], x[:, start:]], 1)

    def actions(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Every policy action in order, (B, K + A, k) latents, means and
        noise, and (B, K + A) validity: the K thoughts (always taken), then
        the answer latents."""
        if not self.think:
            return self.latents, self.means, self.noise, self.valid
        thoughts = self.prompt_latents[:, think_columns(self.prompt_latents.shape[1], self.think)]
        taken = torch.ones(self.valid.shape[0], self.think, dtype=torch.bool, device=self.valid.device)
        return (torch.cat([thoughts, self.latents], 1), torch.cat([self.think_means, self.means], 1),
                torch.cat([self.think_noise, self.noise], 1), torch.cat([taken, self.valid], 1))


def _uniform(rows: int, generator: torch.Generator) -> Tensor:
    """``rows`` uniform [0, 1) draws on the generator's device, on the CPU."""
    return torch.rand(rows, device=generator.device, generator=generator).cpu()


class SumEnv:
    """The running-sum task: prompts are (N, terms) term tensors."""

    codec: AnswerCodec = DIGITS
    roles = ("partial_digit", "silent_end", "term_digit", "answer_digit")
    # Roles of the think span, where the latent computes (the others copy).
    think_roles = ("partial_digit", "silent_end")
    default_max_branch = 48

    def __init__(self, task: SumTask, corpus: Corpus):
        self.task, self.corpus = task, corpus

    def contract(self) -> dict:
        return {"task": self.task.contract()}

    def sample(self, n: int, generator: torch.Generator) -> Tensor:
        return self.task.sample(n, generator)

    def panel(self, n: int, seed: int, device) -> Tensor:
        return panel(self.task, n, seed, device)

    def select(self, prompts: Tensor, rows: Tensor) -> Tensor:
        return prompts[rows.to(prompts.device)]

    def rollout(self, model, decoder, prompts: Tensor, *, noise_scale: float = 0.0,
                generator: torch.Generator | None = None, group: int = 1, branch_at: int = 0,
                prefix: Tensor | None = None) -> Rollout:
        ro = rollout(model, decoder, self.task, prompts, noise_scale=noise_scale, generator=generator, group=group,
                     branch_at=branch_at, prefix=prefix)
        return Rollout(prompts, ro.prompt_latents, torch.ones(ro.prompt_latents.shape[:2], dtype=torch.bool,
                                                              device=ro.prompt_latents.device),
                       ro.latents, ro.means, ro.noise, ro.tokens, ro.valid, ro.rewards,
                       [self.task.parse_answer(r) for r in ro.tokens.cpu().tolist()], ro.group, ro.think)

    def targets(self, prompts: Tensor, per: int = 1, device=None) -> Tensor:
        """The true answers' symbols, ``per`` rows per prompt."""
        return self.encode(prompts.sum(-1).repeat_interleave(per).tolist(), prompts.device)

    def answers(self, prompts: Tensor) -> list[int]:
        """Each prompt's true answer as ``task.parse_answer`` returns it."""
        return prompts.sum(-1).tolist()

    def gold_tokens(self, prompts: Tensor) -> list[list[int]]:
        """Each prompt's reference completion (what a correct free run writes)."""
        return [self.task.completion(row) for row in prompts.tolist()]

    def recoverable(self, written: list[int], gold: list[int]) -> bool:
        """The true answer is still writable after the decoded prefix
        ``written``: no answer digit is committed yet (a wrong partial can be
        recomputed, and the reference is only one of many valid traces)."""
        return ANSWER not in written

    def remaining_steps(self, prompts, row: int, written: list[int], max_len: int | None = None) -> int:
        return self.task.max_completion - len(written)

    def target_reason(self, answer, written: list[int], remaining: int) -> str | None:
        """A named digit answer must be codec-exact and writable from here."""
        if not isinstance(answer, int) or answer < 0:
            return "not_nonnegative_integer"
        digits = str(answer)
        if len(digits) > self.codec.length:
            return "codec_overflow"
        if EOS in written or written.count(ANSWER) > 1:
            return "terminated_or_malformed_prefix"
        if ANSWER not in written:
            needed = 1 + len(digits) + 2  # ANSWER, digits, END_ANSWER, EOS
        else:
            suffix = written[written.index(ANSWER) + 1:]
            if END_ANSWER in suffix:
                if suffix[-1:] != [END_ANSWER] or any(not 0 <= x < 10 for x in suffix[:-1]):
                    return "malformed_answer_prefix"
                if not suffix[:-1] or int("".join(map(str, suffix[:-1]))) != answer:
                    return "wrong_answer_already_committed"
                needed = 1  # EOS
            else:
                if any(not 0 <= x < 10 for x in suffix):
                    return "malformed_answer_prefix"
                prefix = "".join(map(str, suffix))
                significant = prefix.lstrip("0")
                if significant and not digits.startswith(significant):
                    return "incompatible_answer_prefix"
                extra = len(digits) - len(significant)
                if not significant and prefix and answer == 0:
                    extra = 0  # leading zeroes are accepted by SumTask.parse_answer
                needed = extra + 2  # END_ANSWER, EOS
        return None if needed <= remaining else "answer_horizon"

    def encode(self, answers: list, device) -> Tensor:
        return DIGITS.encode([None if a is None else [int(c) for c in str(a)] for a in answers], device)

    def reached(self, ro: Rollout) -> Tensor:
        return self.encode(ro.answers, ro.tokens.device)

    def wrong(self, prompts: Tensor, generator: torch.Generator) -> list:
        """A near miss per prompt (the true sum off by 1 or 10)."""
        offsets = torch.tensor([-10, -1, 1, 10], device=prompts.device)
        pick = torch.randint(0, 4, (len(prompts),), device=prompts.device, generator=generator)
        return (prompts.sum(-1) + offsets[pick]).tolist()

    def role_positions(self, ro: Rollout, generator: torch.Generator) -> dict[str, Tensor]:
        """Per role, one completion slot per row (or -1), from the decoded base
        trajectory: a digit of a written partial (after EQ, in the think span),
        the EQ that ends a silent span, a digit of a term, a digit of the
        answer."""
        tokens, valid = ro.tokens, ro.valid
        digit = (tokens < 10) & valid
        think = ((tokens == END_THINK).long().cumsum(1) == 0) & valid
        after_eq, after_plus = torch.zeros_like(valid), torch.zeros_like(valid)
        run_eq = (tokens == EQ).clone()
        run_plus = (tokens == PLUS).clone()
        for j in range(1, tokens.shape[1]):
            # Carry the most recent operator through a digit run.
            run_eq[:, j] |= run_eq[:, j - 1] & digit[:, j]
            run_plus[:, j] |= run_plus[:, j - 1] & digit[:, j]
        after_eq[:, 1:] = run_eq[:, :-1] & digit[:, 1:]
        after_plus[:, 1:] = run_plus[:, :-1] & digit[:, 1:]
        answer = ((tokens == ANSWER).long().cumsum(1) > 0) & digit
        masks = {"partial_digit": after_eq & think, "silent_end": (tokens == EQ) & think,
                 "term_digit": after_plus & think, "answer_digit": answer}
        for m in masks.values():
            m[:, -1] = False  # the directional test branches right after the slot
        return {role: _pick(m, generator) for role, m in masks.items()}

    def bench(self, model, decoder, split: str = "dev") -> tuple[dict[str, float], list[dict]]:
        if split != "dev":
            raise ValueError("SumTask has one held-out bucket")
        return latent_bench(model, decoder, self.task, self.corpus)


def _pick(m: Tensor, generator: torch.Generator) -> Tensor:
    """One uniformly random True column per row of ``m``, or -1."""
    score = torch.rand(m.shape, device=m.device, generator=generator).masked_fill(~m, -1)
    return torch.where(m.any(1), score.argmax(1), -1)


class TextEnv:
    """DeepMind episodes of a text corpus: prompts are ``Episodes``. RL draws
    exact-gradable train episodes that fit a row (``Episodes.fitting``); the
    gate's held-out prompts and the bench come from dev, the final bench
    from sealed. Prompts end with ``<answer>`` (the corpus's thinking slots,
    if any, are forced inputs), so every completion latent writes the answer
    span: the actions are the answer's latents and the critic's labels its
    text.

    ``think`` K > 0 (a model pretrained without slots): K free thinking
    slots before ``</think>``, policy actions like the answer's (latents
    for the latent arm, text tokens for the token arm). The pools and panels
    are those that fit with the K slots."""

    codec: AnswerCodec = BYTES
    # The answer's first latent (which commits to the answer's start, after
    # the silent read of the prompt) and a later one before </answer>.
    roles = ("first", "later")
    think_roles = roles
    default_max_branch = 4
    gated = False

    def __init__(self, corpus: TextCorpus, max_answer: int = 32, think: int = 0, static_kv: bool = False,
                 think_positions: int | None = None, think_window: int | None = None, thought_noise: bool = True,
                 own_thought_rows: bool = False, draft_period: int | None = None):
        self.draft_period = draft_period
        if think_window is not None and (think_positions not in (None, think_window) or not 1 <= think_window <= think):
            raise ValueError("a workspace holds between one and all thoughts, in as many positions")
        think_positions = think_window if think_window is not None else think_positions
        self.think_window = think_window
        if not thought_noise and (not think or think_window is not None):
            raise ValueError("noise-free thoughts are full-history free thoughts")
        self.thought_noise = thought_noise
        if think < 0 or think and corpus.slots:
            raise ValueError("free thinking slots go on a corpus without forced slots")
        self.think_positions = think if think_positions is None else think_positions
        if own_thought_rows and (not think or think_window is not None or self.gated):
            raise ValueError("own thought rows are for free thoughts, in place of a workspace")
        self.own_thought_rows = own_thought_rows
        if not (0 <= self.think_positions <= think if self.gated or own_thought_rows else 1 <= self.think_positions <= think or self.think_positions == think == 0):
            raise ValueError("the thoughts share between one and all of their own positions")
        self.corpus, self.vocab, self.max_answer, self.think = corpus, corpus.vocab, max_answer, think
        # Latent rollouts on static caches and CUDA graphs (``decode``): rl.py's, recorded in its contract.
        self.static_kv = static_kv
        self.slots = corpus.slots + think  # every prompt's slot count
        # Fitting is a matter of positions: the pools are those of a row with the shared positions' slots.
        held = corpus.slots + self.think_positions
        self.train = self._pool(corpus.splits["train"]).fitting(corpus.seq_len, held)
        self.dev = self._pool(corpus.splits["dev"]).fitting_as_bytes(corpus.seq_len, held)
        modules = np.array(self.train.modules)
        self.by_module = {m: np.flatnonzero(modules == m) for m in sorted(set(self.train.modules))}

    def _pool(self, episodes: Episodes) -> Episodes:
        """Exact-gradable episodes whose gold answer the critic's codec holds
        (else its label would be the null answer) and a free run can write
        with ``</answer>`` inside the answer budget."""
        fits = np.fromiter((len(a.encode("utf-8")) <= BYTES.length for a in episodes.answers), dtype=bool,
                           count=len(episodes))
        keep = episodes.gradable & fits & (episodes.answer_ids.lengths + 1 <= self.max_answer)
        return episodes.select(np.flatnonzero(keep))

    def thought_row_start(self) -> int:
        """The first thought's column position at the train pool's mean prompt length."""
        return round(float(self.train.question_ids.lengths.mean())) + 2  # after <eot> and <think>

    def contract(self) -> dict:
        return {"data": self.corpus.contract(), **({"think": {"slots": self.think} | ({} if self.thought_noise else {"noise": "off"}) | ({"positions": self.think_positions}
                                                  if self.think_positions != self.think else {}) | ({"window": self.think_window} if self.think_window else {}) | ({"thought_rows": "own"} if self.own_thought_rows else {})}
                                                 if self.think else {}),
                "rl_pool": {"rule": "gradable, answer <= codec bytes and < max_answer tokens; train fitting, "
                                    "held-out dev fitting_as_bytes",
                            "train_size": len(self.train), "dev_size": len(self.dev), "max_answer": self.max_answer}}

    def sample(self, n: int, generator: torch.Generator) -> Episodes:
        index = (_uniform(n, generator) * len(self.train)).long().clamp(max=len(self.train) - 1)
        return self.train.select(index.numpy())

    def panel(self, n: int, seed: int, device=None) -> Episodes:
        """A fixed sample of ``n`` held-out dev prompts."""
        return self.dev.select(np.sort(np.random.default_rng(seed).permutation(len(self.dev))[:n]))

    def select(self, prompts: Episodes, rows: Tensor) -> Episodes:
        return prompts.select(rows.cpu().numpy())

    def rollout(self, model, decoder, prompts: Episodes, *, noise_scale: float = 0.0,
                generator: torch.Generator | None = None, group: int = 1, branch_at: int = 0,
                prefix: Tensor | None = None, forced: Tensor | None = None, bottleneck: bool = False,
                noise_at: str = "both", std=None, decode_generator: torch.Generator | None = None,
                horizon: Tensor | None = None, think_forced: Tensor | None = None,
                think_override: Tensor | None = None, thought_noise: bool = True,
                answer_noise: bool = True, answer_pairs: bool = False, noise_map=None) -> Rollout:
        ro = episode_rollout(model, decoder, prompts, slots=self.slots, max_answer=self.max_answer,
                             noise_scale=noise_scale, generator=generator, group=group, branch_at=branch_at,
                             prefix=prefix, forced=forced, bottleneck=bottleneck, noise_at=noise_at, std=std,
                             think=bool(self.think), think_positions=self.think_positions, own_thought_rows=self.own_thought_rows, decode_generator=decode_generator, horizon=horizon,
                             think_forced=think_forced, think_override=think_override,
                             thought_noise=thought_noise and self.thought_noise,
                             shared_thoughts=not self.thought_noise and group > 1,
                             answer_noise=answer_noise, static_kv=self.static_kv and self.think_window is None, answer_pairs=answer_pairs,
                             think_window=self.think_window,
                             noise_map=noise_map, draft_period=self.draft_period)
        return Rollout(prompts, ro.prompt_latents, ro.prompt_valid, ro.latents, ro.means, ro.noise, ro.tokens,
                       ro.valid, ro.rewards, ro.answers, ro.group, ro.valid.clone(), ro.think, ro.think_means,
                       ro.think_noise, self.think_positions, self.think_window, ro.prompt_tokens,
                       own_thought_rows=self.own_thought_rows)

    def targets(self, prompts: Episodes, per: int = 1, device=None) -> Tensor:
        return self.encode([a for a in prompts.answers for _ in range(per)], device)

    def answers(self, prompts: Episodes) -> list[str]:
        return list(prompts.answers)

    @cached_property
    def lattices(self) -> LatticeBuilder:
        return LatticeBuilder(self.vocab)

    def answer_lattice(self, prompts: Episodes, per: int = 1, device=None) -> AnswerLattice:
        """The gold answers' byte lattices (``marginal.py``), ``per`` rows each."""
        return self.lattices([a for a in prompts.answers for _ in range(per)], device)

    def gold_tokens(self, prompts: Episodes) -> list[list[int]]:
        return [[*map(int, prompts.answer_ids[i]), self.vocab.end_answer] for i in range(len(prompts))]

    def recoverable(self, written: list[int], gold: list[int]) -> bool:
        """Can fixed answer bytes prefix the complete ``gold_tokens`` answer?

        ``gold`` includes its final ``end_answer`` marker; malformed gold or
        special tokens in ``written`` are rejected. Alternate BPE tokenizations
        of the same bytes are valid. Use ``target_reason`` to check the horizon.
        """
        prefix = self.prefix_bytes(written)
        target = self.prefix_bytes(gold[:-1]) if gold[-1:] == [self.vocab.end_answer] else None
        return prefix is not None and target is not None and target.startswith(prefix)

    def prefix_bytes(self, written: list[int]) -> bytes | None:
        if any(not 0 <= token < self.vocab.text_ids for token in written):
            return None
        return b"".join(self.vocab.token_bytes(token) for token in written)

    @cached_property
    def pieces_by_first_byte(self):
        pieces: dict[int, set[bytes]] = {}
        for token in range(self.vocab.text_ids):
            piece = self.vocab.token_bytes(token)
            if piece:
                pieces.setdefault(piece[0], set()).add(piece)
        return {first: tuple(sorted(values)) for first, values in pieces.items()}

    def minimum_tokens(self, text: bytes) -> int | None:
        """Exact shortest generatable token segmentation, not canonical BPE.

        A selected answer is at most 32 bytes. The dynamic program therefore
        checks only short suffixes against vocabulary pieces sharing a byte.
        """
        distances = [len(text) + 1] * (len(text) + 1)
        distances[0] = 0
        for start, first in enumerate(text):
            if distances[start] > len(text):
                continue
            for piece in self.pieces_by_first_byte.get(first, ()):
                if text.startswith(piece, start):
                    end = start + len(piece)
                    distances[end] = min(distances[end], distances[start] + 1)
        return distances[-1] if distances[-1] <= len(text) else None

    def remaining_steps(self, prompts: Episodes, row: int, written: list[int], max_len: int | None = None) -> int:
        room = (self.corpus.seq_len if max_len is None else max_len) - len(
            prompts.prompt(row, self.corpus.slots + self.think_positions))
        return min(self.max_answer, room) - len(written)

    def target_reason(self, answer, written: list[int], remaining: int) -> str | None:
        """Validate the exact named event used by critic and rollout counting."""
        if not isinstance(answer, str):
            return "not_parseable_text"
        target = answer.encode("utf-8")
        if len(target) > self.codec.length:
            return "codec_overflow"
        prefix = self.prefix_bytes(written)
        if prefix is None:
            return "special_in_fixed_prefix"
        if not target.startswith(prefix):
            return "incompatible_answer_prefix"
        required = self.minimum_tokens(target[len(prefix):])
        if required is None:
            return "unspellable_answer_suffix"
        return None if required + 1 <= remaining else "answer_horizon"

    def gold_support(self, ro: Rollout) -> Tensor:
        """(B, A): whether each completion slot's fixed past still admits the
        gold answer, i.e. its decoded prefix holds no special token and its
        bytes prefix the gold answer's. Where it does not, every continuation
        misses gold, so the true gradient of gold reach with respect to that
        slot's action (and every later one) is exactly zero. The slot's own
        action stays editable: the prefix excludes its decoded token."""
        gold = [a.encode("utf-8") for a in ro.prompts.answers for _ in range(ro.group)]
        tokens, valid = ro.tokens.cpu().tolist(), ro.valid.cpu()
        out = torch.zeros(valid.shape, dtype=torch.bool)
        for r, (row, target) in enumerate(zip(tokens, gold)):
            prefix = b""
            for j, token in enumerate(row):
                if not valid[r, j]:
                    break
                out[r, j] = True
                if not 0 <= token < self.vocab.text_ids:
                    break
                prefix += self.vocab.token_bytes(token)
                if not target.startswith(prefix):
                    break
        return out.to(ro.valid.device)

    def gold_sequences(self, prompts: Episodes, device) -> tuple[Tensor, Tensor, Tensor]:
        """Teacher-forced episodes for the SFT arms: (tokens (B, P + A), real
        keys, answer targets (B, P + A - 1) marking the next-token targets
        that are gold answer tokens or ``</answer>``). Prompts left-padded as
        in a rollout, answers right-padded."""
        if self.think:
            raise ValueError("gold sequences have no reference thoughts")
        return self._gold_rows(prompts, device)

    def _gold_rows(self, prompts: Episodes, device) -> tuple[Tensor, Tensor, Tensor]:
        prompts_ids = [prompts.prompt(i, self.corpus.slots) for i in range(len(prompts))]
        answers = self.gold_tokens(prompts)
        p, a = max(map(len, prompts_ids)), max(map(len, answers))
        pad = self.vocab.pad
        tokens = torch.full((len(prompts), p + a), pad, dtype=torch.long)
        key_valid = torch.zeros(len(prompts), p + a, dtype=torch.bool)
        for i, (q, ans) in enumerate(zip(prompts_ids, answers)):
            tokens[i, p - len(q) : p] = torch.tensor(q)
            tokens[i, p : p + len(ans)] = torch.tensor(ans)
            key_valid[i, p - len(q) : p + len(ans)] = True
        targets = key_valid[:, 1:].clone()
        targets[:, : p - 1] = False
        return tokens.to(device), key_valid.to(device), targets.to(device)

    def gold_after_thoughts(self, prompts: Episodes, per: int, device) -> tuple[Tensor, Tensor, Tensor]:
        """``gold_sequences`` of a thinking run's rows: the slotless prompt then the gold answer, each
        prompt ``per`` times; ``latent_terms`` splices each row's recorded thoughts before the closers."""
        return tuple(x.repeat_interleave(per, 0) for x in self._gold_rows(prompts, device))

    def encode(self, answers: list, device) -> Tensor:
        return BYTES.encode([None if a is None else list(a.encode("utf-8")) for a in answers], device)

    def reached(self, ro: Rollout) -> Tensor:
        return self.encode(ro.answers, ro.tokens.device)

    def wrong(self, prompts: Episodes, generator: torch.Generator) -> list:
        """Per prompt, the true answer of another train episode of the same
        module whose answer differs: a well-formed, same-kind wrong answer
        (exact-match grading has no notion of a near miss)."""
        out = []
        draws = _uniform(64 * len(prompts), generator).view(len(prompts), 64)
        for i, (module, gold) in enumerate(zip(prompts.modules, prompts.answers)):
            pool = self.by_module[module]
            picks = (draws[i] * len(pool)).long().clamp(max=len(pool) - 1)
            out.append(next((self.train.answers[pool[int(j)]] for j in picks
                             if self.train.answers[pool[int(j)]] != gold), None))
        return out

    def role_positions(self, ro: Rollout, generator: torch.Generator) -> dict[str, Tensor]:
        """``first``: slot 0 when it decodes to an answer token (not an
        immediate ``</answer>``); ``later``: a random slot 1.. before the
        row's ``</answer>``. Either needs a next slot in the row's window (the
        directional test branches right after it)."""
        written = ro.valid & (ro.tokens != self.vocab.end_answer)
        written[:, :-1] &= ro.valid[:, 1:]
        written[:, -1] = False
        first = torch.where(written[:, 0], 0, -1)
        later = written.clone()
        later[:, 0] = False
        return {"first": first, "later": _pick(later, generator)}

    def bench(self, model, decoder, split: str = "dev") -> tuple[dict[str, float], list[dict]]:
        return text_latent_bench(model, {"": decoder}, self.corpus, split=split)

    def token_rollout(self, lm, prompts: Episodes, *, temperature: float = 0.0,
                      generator: torch.Generator | None = None, group: int = 1):
        return token_episode_rollout(lm, prompts, slots=self.slots, max_answer=self.max_answer,
                                     temperature=temperature, generator=generator, group=group,
                                     think=bool(self.think))

    def token_bench(self, lm, split: str = "dev") -> tuple[dict[str, float], list[dict]]:
        return text_token_bench(lm, self.corpus, split=split)


@dataclass
class Pretrained:
    model: LatentModel | TokenLM
    env: SumEnv | TextEnv
    contract: dict
    digest: str
    state: dict


def load_pretrained(path: Path, device, *, arm: str, verify_corpus: bool = True) -> Pretrained:
    """A finished pretraining checkpoint of ``arm`` (latent or token) and the
    environment of its data. A text corpus must still match the contract the
    run was bound to (root, manifest hash, vocabulary, episode schema)."""
    state, digest = load_parent(path)
    contract = state["contract"]
    if contract["stage"] != "pretrain" or contract["arm"] != arm:
        raise SystemExit(f"{path} is not a {arm} pretraining checkpoint")
    if "data" in contract:
        data = contract["data"]
        corpus = TextCorpus(Path(data["root"]), seq_len=data["seq_len"], dm_fraction=data["dm_fraction"],
                            gradable_weight=data["gradable_weight"], slots=data["slots"], seed=data["seed"],
                            slot_sampling=data.get("slot_sampling", "fixed"), row_episodes=data.get("row_episodes"),
                            verify=verify_corpus)
        if corpus.contract() != data:
            raise SystemExit(f"{data['root']}: corpus contract differs from the checkpoint's")
        env = TextEnv(corpus)
        vocab = corpus.vocab.size
    else:
        task = SumTask(**{k: v for k, v in contract["task"].items() if k != "schema"})
        if task.contract() != contract["task"]:
            raise SystemExit("task schema mismatch")
        opt = contract["optimization"]
        env = SumEnv(task, Corpus(task, opt["corpus_seed"], opt["trace_fraction"], device))
        vocab = task.vocab
    if arm == "latent":
        cfg = LatentConfig(**{f.name: contract["config"][f.name] for f in fields(LatentConfig)})
        if cfg.vocab != vocab:
            raise SystemExit("checkpoint vocabulary differs from its data's")
        model = LatentModel(cfg)
    else:
        model = TokenLM(**contract["token"])
    model.load_state_dict(state["model"])
    return Pretrained(model.to(device).eval(), env, contract, digest, state)
