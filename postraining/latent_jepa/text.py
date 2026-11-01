"""Real text for the latent JEPA: a corpus of math web text and DeepMind
Mathematics episodes, in bytes (``build_corpus.py``) or a small BPE
(``build_token_corpus.py``, the same documents and episodes re-encoded),
its training batches, and DeepMind free-run episodes for benches and RL.
The corpus manifest records its vocabulary (``vocab.py``); everything here
reads ids through it.

Episode (canonical contract: the bare problem is the prompt; the completion
opens with ``<think>`` and ends with the answer span)::

    <eot> question <think> <slot>*K </think> <answer> answer </answer>

K thinking slots carry no token target. Rows are packed: web rows are
random windows of the EOT-delimited web stream, DeepMind rows hold whole
episodes back to back, PAD after the last. Every EOT opens a segment (the
model restarts positions there and attends within it), so an episode sits
at positions 0.. exactly as in a rollout.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from . import vocab as V
from .decode import KEPT_DECODERS, static_decoder
from .model import compress_thought_positions, own_thought_positions, padded_mask, workspace_positions
from .telemetry import to_device

CORPUS_SCHEMAS = {V.SCHEMA: "latent_jepa_byte_corpus/v1", V.BPE_SCHEMA: "latent_jepa_token_corpus/v1"}
EPISODE_SCHEMA = "bare_problem_think_slots_answer/v2"
# Region of each token (the target's region decides where its loss is reported).
WEB, PROMPT, SLOT_REGION, ANSWER_REGION = 0, 1, 2, 3
REGIONS = {"web": WEB, "dm_prompt": PROMPT, "dm_slot": SLOT_REGION, "dm_answer": ANSWER_REGION}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


EPISODE_OVERHEAD = 5  # EOT, THINK, END_THINK, ANSWER, END_ANSWER
# The most thinking slots a held-out panel is built for: the paired panel
# holds the dev episodes that fit at this count, so models trained with any
# slot count up to it score the same text.
PANEL_SLOTS = 16
# How a training episode's slot count K is drawn: always the corpus's count,
# or ``mixed``: half the episodes hold K, the rest uniformly 0..K-1, so every
# count up to K is in distribution (the evaluation's slot-count curve) while
# the full chain keeps most of the signal (each slot j is trained in at least
# half the episodes).
SLOT_SAMPLING = ("fixed", "mixed")


def prompt_ids(vocab: V.Vocabulary, question, slots: int) -> list[int]:
    """Everything before the first free answer token (``question`` as ids)."""
    return [vocab.eot, *map(int, question), vocab.think, *[vocab.slot] * slots, vocab.end_think, vocab.answer]


def episode_ids(vocab: V.Vocabulary, question, answer, slots: int) -> tuple[list[int], list[int]]:
    """(ids, regions) of one teacher-forced episode (question and answer as
    ids)."""
    prompt = prompt_ids(vocab, question, slots)
    answer_ids = [*map(int, answer), vocab.end_answer]
    regions = [PROMPT] * len(prompt) + [ANSWER_REGION] * len(answer_ids)
    for i, t in enumerate(prompt):
        if t == vocab.slot:
            regions[i] = SLOT_REGION
    return prompt + answer_ids, regions


def parse_answer(vocab: V.Vocabulary, ids: list[int]) -> str | None:
    """The answer text of generated ids (the tokens after ``<answer>``), or
    None: no ``</answer>``, a special inside the span, or invalid UTF-8."""
    if vocab.end_answer not in ids:
        return None
    return vocab.decode(ids[: ids.index(vocab.end_answer)])


@dataclass
class Ragged:
    """Variable-length id sequences: row i is ``flat[offsets[i]:offsets[i + 1]]``
    (uint16 ids, as the corpus streams store them)."""

    flat: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_lists(cls, rows: list) -> "Ragged":
        lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
        if rows and all(isinstance(r, bytes) for r in rows):
            flat = np.frombuffer(b"".join(rows), dtype=np.uint8).astype(np.uint16)
        else:
            flat = np.fromiter(chain.from_iterable(rows), dtype=np.uint16, count=int(lengths.sum()))
        return cls(flat, np.concatenate([[0], np.cumsum(lengths)]))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self.flat[self.offsets[i] : self.offsets[i + 1]]

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    @classmethod
    def concat(cls, a: "Ragged", b: "Ragged") -> "Ragged":
        return cls(np.concatenate([a.flat, b.flat]), np.concatenate([a.offsets, a.offsets[-1] + b.offsets[1:]]))

    def take(self, index) -> "Ragged":
        index = np.asarray(index, dtype=np.int64)
        lengths = self.lengths[index]
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        if np.all(index[1:] > index[:-1]):
            # An ordered subset (a split): a byte mask, not int64 indices.
            keep = np.zeros(len(self), dtype=bool)
            keep[index] = True
            return Ragged(self.flat[np.repeat(keep, self.lengths)], offsets)
        within = np.arange(offsets[-1]) - np.repeat(offsets[:-1], lengths)
        return Ragged(self.flat[np.repeat(self.offsets[index], lengths) + within], offsets)


@dataclass
class Episodes:
    vocab: V.Vocabulary
    questions: list[str]
    answers: list[str]
    modules: list[str]
    gradable: np.ndarray
    question_ids: Ragged
    answer_ids: Ragged

    @classmethod
    def from_frame(cls, vocab: V.Vocabulary, frame: pd.DataFrame, question_ids: Ragged | None = None,
                   answer_ids: Ragged | None = None) -> "Episodes":
        """``question_ids``/``answer_ids``: the rows already encoded (a
        corpus's stored encoding); else encoded here."""
        questions, answers = frame["question"].tolist(), frame["answer"].tolist()
        if question_ids is None:
            question_ids = Ragged.from_lists(vocab.encode_batch(questions))
            answer_ids = Ragged.from_lists(vocab.encode_batch(answers))
        return cls(vocab, questions, answers, frame["module"].tolist(), frame["gradable"].to_numpy(bool),
                   question_ids, answer_ids)

    def __len__(self) -> int:
        return len(self.questions)

    def extended(self, other: "Episodes") -> "Episodes":
        """This pool with ``other``'s rows after its own: this pool's indices keep their meaning."""
        return Episodes(self.vocab, self.questions + other.questions, self.answers + other.answers, self.modules + other.modules,
                        np.concatenate([self.gradable, other.gradable]), Ragged.concat(self.question_ids, other.question_ids),
                        Ragged.concat(self.answer_ids, other.answer_ids))

    def select(self, index) -> "Episodes":
        index = np.asarray(index, dtype=np.int64)
        return Episodes(self.vocab, [self.questions[i] for i in index], [self.answers[i] for i in index],
                        [self.modules[i] for i in index], self.gradable[index], self.question_ids.take(index),
                        self.answer_ids.take(index))

    def ids(self, i: int, slots: int) -> tuple[list[int], list[int]]:
        return episode_ids(self.vocab, self.question_ids[i], self.answer_ids[i], slots)

    def prompt(self, i: int, slots: int) -> list[int]:
        return prompt_ids(self.vocab, self.question_ids[i], slots)

    def lengths(self, slots: int) -> np.ndarray:
        return self.question_ids.lengths + self.answer_ids.lengths + EPISODE_OVERHEAD + slots

    def fitting(self, seq_len: int, slots: int) -> "Episodes":
        """Episodes whose full sequence fits one row (training skips the
        rest)."""
        return self.select(np.flatnonzero(self.lengths(slots) <= seq_len))

    def fitting_as_bytes(self, seq_len: int, slots: int) -> "Episodes":
        """Episodes that would fit one row even one token per UTF-8 byte. A
        token is at least a byte, so this is the same set of episodes under
        every vocabulary (the benches' and paired panels' rule); under the
        byte vocabulary it is ``fitting``."""
        text = np.fromiter((len(q.encode("utf-8")) + len(a.encode("utf-8")) for q, a in zip(self.questions, self.answers)),
                           dtype=np.int64, count=len(self))
        return self.select(np.flatnonzero(text + EPISODE_OVERHEAD + slots <= seq_len))

    def panel(self, per_module: int, seed: int, *, gradable_only: bool = True) -> "Episodes":
        """A fixed per-module sample (sorted by module, then draw order)."""
        rng = np.random.default_rng(seed)
        modules = np.array(self.modules)
        picks = []
        for module in sorted(set(self.modules)):
            rows = np.flatnonzero(modules == module)
            if gradable_only and not self.gradable[rows[0]]:
                continue
            picks.extend(rng.permutation(rows)[:per_module].tolist())
        return self.select(picks)


class TextCorpus:
    """The corpus at ``root``, verified against its manifest, its vocabulary,
    and its training batches. ``batches`` draws on a numpy generator owned by
    the corpus (``state``/``set_state`` for exact resume). ``slots`` is the
    thinking-slot count of held-out episodes and the most a training episode
    holds; ``slot_sampling`` draws each training episode's count. ``resident``:
    read the web training stream into memory rather than mapping it; a
    training run's random row reads otherwise fault pages in from disk
    whenever the page cache cannot hold the stream (tens of ms per batch)."""

    def __init__(self, root: Path, *, seq_len: int, dm_fraction: float, gradable_weight: float, slots: int,
                 seed: int, slot_sampling: str = "fixed", row_episodes: int | None = None, verify: bool = True,
                 resident: bool = False):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text())
        vocab_contract = self.manifest.get("vocab", {})
        if self.manifest.get("schema") != CORPUS_SCHEMAS.get(vocab_contract.get("schema")):
            raise SystemExit(f"{self.root}: not a corpus of a known schema and vocabulary")
        if verify:
            for name, entry in self.manifest["outputs"].items():
                if sha256_file(self.root / name) != entry["sha256"]:
                    raise SystemExit(f"{self.root / name}: SHA-256 does not match the manifest")
        self.manifest_sha256 = sha256_file(manifest_path)
        self.vocab = V.from_contract(vocab_contract, self.root)
        self.seq_len, self.dm_fraction, self.gradable_weight, self.slots = seq_len, dm_fraction, gradable_weight, slots
        if slot_sampling not in SLOT_SAMPLING or (slot_sampling == "mixed" and not slots):
            raise ValueError(f"slot_sampling is one of {SLOT_SAMPLING}; mixed needs slots to draw from")
        if slots > PANEL_SLOTS:
            raise ValueError(f"the held-out panels hold episodes that fit at {PANEL_SLOTS} slots at most")
        if row_episodes is not None and row_episodes < 1:
            raise ValueError("row_episodes caps the episodes packed per row; it must be positive")
        self.seed, self.slot_sampling, self.row_episodes = seed, slot_sampling, row_episodes
        self.web = np.load(self.root / "web_train.npy", mmap_mode=None if resident else "r")
        self.web_val = np.load(self.root / "web_val.npy")
        frame = pd.read_parquet(self.root / "dm.parquet", columns=["module", "split", "question", "answer", "gradable"])
        encoded = {}
        stored = [f"dm_{part}_{kind}.npy" for part in ("question", "answer") for kind in ("ids", "offsets")]
        if isinstance(self.vocab, V.BPE):
            # The corpus's stored encoding, row-aligned with dm.parquet.
            if not set(stored) <= set(self.manifest["outputs"]):
                raise SystemExit(f"{self.root}: a BPE corpus lists its DeepMind encodings among its outputs")
            for part in ("question", "answer"):
                r = Ragged(np.load(self.root / f"dm_{part}_ids.npy"), np.load(self.root / f"dm_{part}_offsets.npy"))
                if (len(r) != len(frame) or r.offsets[0] != 0 or r.offsets[-1] != r.flat.size or (r.lengths < 0).any()
                        or (r.flat.size and int(r.flat.max()) >= self.vocab.text_ids)):
                    raise SystemExit(f"{self.root}: stored DeepMind {part}s are not text ids row-aligned with dm.parquet")
                encoded[f"{part}_ids"] = r
        elif any((self.root / name).exists() for name in stored):
            raise SystemExit(f"{self.root}: stored DeepMind encodings in a byte corpus")
        self.splits = {}
        for s in ("train", "dev", "sealed"):
            rows = np.flatnonzero((frame["split"] == s).to_numpy())
            self.splits[s] = Episodes.from_frame(self.vocab, frame.iloc[rows].reset_index(drop=True),
                                                 **{k: r.take(rows) for k, r in encoded.items()})
        train = self.splits["train"]
        weights = np.where(train.gradable, gradable_weight, 1.0)
        self.train_cdf = np.cumsum(weights / weights.sum())
        self.rng = np.random.default_rng(seed)

    def contract(self) -> dict:
        return {"root": str(self.root.resolve()), "manifest_sha256": self.manifest_sha256,
                "vocab": self.vocab.contract(), "episode_schema": EPISODE_SCHEMA, "seq_len": self.seq_len, "dm_fraction": self.dm_fraction,
                "gradable_weight": self.gradable_weight, "slots": self.slots, "seed": self.seed,
                # Absent is fixed: the contracts of runs before slot sampling.
                **({"slot_sampling": self.slot_sampling} if self.slot_sampling != "fixed" else {}),
                **({"row_episodes": self.row_episodes} if self.row_episodes is not None else {})}

    def state(self) -> dict:
        return self.rng.bit_generator.state

    def set_state(self, state: dict):
        self.rng.bit_generator.state = state

    # -- rows ---------------------------------------------------------------
    def _web_rows(self, stream: np.ndarray, starts: np.ndarray) -> np.ndarray:
        return np.asarray(stream[starts[:, None] + np.arange(self.seq_len)], dtype=np.int64)

    def _dm_rows(self, episodes: Episodes, order: np.ndarray, rows: int,
                 slots: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        """Pack episodes in ``order`` into ``rows`` rows, the j-th with
        ``slots[j]`` thinking slots (default: the corpus's count); returns
        ids, regions and how many episodes were consumed (episodes longer
        than a row are skipped), at most ``row_episodes`` per row."""
        t = self.seq_len
        cap = self.row_episodes or t
        ids = np.full((rows, t), self.vocab.pad, dtype=np.int64)
        regions = np.full((rows, t), -1, dtype=np.int64)
        used, r, fill, held = 0, 0, 0, 0
        while r < rows:
            if used >= len(order):
                raise RuntimeError("ran out of episodes while packing")
            i = int(order[used])
            seq, reg = episodes.ids(i, self.slots if slots is None else int(slots[used]))
            if len(seq) > t:
                used += 1
                continue
            if fill + len(seq) > t or held == cap:
                r, fill, held = r + 1, 0, 0
                continue
            ids[r, fill : fill + len(seq)] = seq
            regions[r, fill : fill + len(seq)] = reg
            fill += len(seq)
            held += 1
            used += 1
        return ids, regions, used

    def layout(self, ids: np.ndarray) -> np.ndarray:
        """Segment ids: a new segment at every EOT (a row's leading partial
        document is segment 0)."""
        return np.cumsum(ids == self.vocab.eot, axis=1)

    def _batch(self, web_starts: np.ndarray, web_stream: np.ndarray, episodes: Episodes, order: np.ndarray,
               dm_rows: int, device) -> dict[str, Tensor]:
        web = self._web_rows(web_stream, web_starts)
        dm, dm_regions, _ = self._dm_rows(episodes, order, dm_rows)
        ids = np.concatenate([dm, web])
        regions = np.concatenate([dm_regions, np.full_like(web, WEB)])
        tokens = torch.from_numpy(ids)
        return {"tokens": tokens.to(device), "valid": torch.from_numpy(ids != self.vocab.pad).to(device),
                "segments": torch.from_numpy(self.layout(ids)).to(device),
                "regions": torch.from_numpy(regions).to(device)}

    def batches(self, batch: int, count: int, device) -> dict[str, Tensor]:
        """``count`` training batches, each (count, B, T): ``dm_fraction`` of
        rows are packed train episodes (gradable modules weighted
        ``gradable_weight``), the rest web windows."""
        dm_rows = int(round(batch * self.dm_fraction))
        web_rows = batch - dm_rows
        starts = self.rng.integers(0, len(self.web) - self.seq_len, size=(count * web_rows,))
        # Enough episodes for every DM row (each row holds at least one).
        draws = np.searchsorted(self.train_cdf, self.rng.random(count * dm_rows * (self.seq_len // 16 + 1)))
        draws = np.minimum(draws, len(self.splits["train"]) - 1)
        slots = None
        if self.slot_sampling == "mixed":
            short = self.rng.random(len(draws)) < 0.5
            slots = np.where(short, self.rng.integers(0, self.slots, size=len(draws)), self.slots)
        web = self._web_rows(self.web, starts).reshape(count, web_rows, self.seq_len)
        dm, dm_regions, _ = self._dm_rows(self.splits["train"], draws, count * dm_rows, slots)
        dm, dm_regions = dm.reshape(count, dm_rows, -1), dm_regions.reshape(count, dm_rows, -1)
        ids = np.concatenate([dm, web], 1)
        regions = np.concatenate([dm_regions, np.full_like(web, WEB)], 1)
        segments = self.layout(ids.reshape(-1, self.seq_len)).reshape(ids.shape)
        return {"tokens": torch.from_numpy(ids).to(device), "valid": torch.from_numpy(ids != self.vocab.pad).to(device),
                "segments": torch.from_numpy(segments).to(device), "regions": torch.from_numpy(regions).to(device)}

    def validation(self, rows: int, device, seed: int = 9) -> dict[str, Tensor]:
        """A fixed held-out batch packed like training rows: dev episodes and
        web-val windows. Its text depends on the vocabulary (windows and
        packing are in tokens)."""
        rng = np.random.default_rng(seed)
        dm_rows = int(round(rows * self.dm_fraction))
        dev = self.splits["dev"]
        starts = rng.integers(0, len(self.web_val) - self.seq_len, size=(rows - dm_rows,))
        return self._batch(starts, self.web_val, dev, rng.permutation(len(dev)), dm_rows, device)

    def paired_validation(self, rows: int, device, seed: int = 9) -> dict[str, Tensor]:
        """A fixed held-out batch that holds the same text under every
        vocabulary: one item per row, from its EOT — a dev episode that fits
        a row as bytes (``fitting_as_bytes``), or the start of a web-val
        document — chosen in an order that depends only on the item counts
        (identical across vocabularies built from one parent corpus).
        The dev episodes are those that fit at ``PANEL_SLOTS`` slots, so the
        text is also the same under every slot count (an episode holds this
        corpus's ``slots``, which are never scored). ``paired`` marks a dev
        episode whole, and a web document up to its
        last word boundary (``word_cut``) within the ``seq_len - 1`` text
        bytes a byte row holds, a token boundary in every vocabulary. bpb
        over the paired targets is then exactly the same text with the same
        preceding context in every vocabulary, and no target crosses into
        another item."""
        rng = np.random.default_rng(seed)
        dm_rows = int(round(rows * self.dm_fraction))
        dev = self.splits["dev"].fitting_as_bytes(self.seq_len, PANEL_SLOTS)
        starts = np.flatnonzero(self.web_val == self.vocab.eot)
        if dm_rows > len(dev) or rows - dm_rows > len(starts):
            raise SystemExit(f"{self.root}: too few dev episodes or web-val documents for {rows} paired rows")
        ends = np.append(starts[1:], len(self.web_val))
        ids = np.full((rows, self.seq_len), self.vocab.pad, dtype=np.int64)
        regions = np.full((rows, self.seq_len), -1, dtype=np.int64)
        for r, i in enumerate(rng.permutation(len(dev))[:dm_rows]):
            seq, reg = dev.ids(int(i), self.slots)
            ids[r, : len(seq)], regions[r, : len(seq)] = seq, reg
        docs = rng.permutation(len(starts))[: rows - dm_rows]
        for r, d in enumerate(docs, start=dm_rows):
            doc = self.web_val[starts[d] : min(ends[d], starts[d] + self.seq_len)]
            ids[r, : len(doc)], regions[r, : len(doc)] = doc, WEB
        valid = ids != self.vocab.pad
        covered = np.cumsum(np.asarray(self.vocab.byte_lengths)[ids] * valid, axis=1)  # EOT counts one
        limit = np.full(rows, self.seq_len)
        for r in range(dm_rows, rows):
            text = b"".join(self.vocab.token_bytes(int(t)) for t in ids[r, 1:][valid[r, 1:]])
            d = docs[r - dm_rows]
            limit[r] = 1 + word_cut(text, self.seq_len - 1, complete=ends[d] - starts[d] <= self.seq_len)
            if limit[r] > 1 and not (covered[r] == limit[r]).any():
                raise RuntimeError("a word boundary is not a token boundary")
        return {"tokens": torch.from_numpy(ids).to(device), "valid": torch.from_numpy(valid).to(device),
                "segments": torch.from_numpy(self.layout(ids)).to(device),
                "regions": torch.from_numpy(regions).to(device),
                "paired": torch.from_numpy(valid & (covered <= limit[:, None])).to(device)}


def word_cut(text: bytes, limit: int, complete: bool) -> int:
    """Bytes of ``text`` (a document's first bytes; ``complete`` if it is
    the whole document) kept by a cut at most ``limit`` bytes in: the whole
    document if it fits, else up to the last space before ``limit`` that
    follows a non-space character. Every vocabulary here has a token
    boundary there: bytes trivially, and the BPE because its pre-tokenizer
    (GPT-2's pattern, which only ever attaches a space to the front of a
    piece) splits there and BPE merges never cross a split. The cut reads
    only the first ``limit`` bytes, which every vocabulary's row holds, so
    it is the same everywhere. 0 if there is no such space."""
    if complete and len(text) <= limit:
        return len(text)
    head = text[:limit].decode("utf-8", errors="ignore")  # drops only a cut trailing character
    position = len(head.encode("utf-8"))
    for i in range(len(head) - 1, 0, -1):
        position -= len(head[i].encode("utf-8"))
        if head[i] == " " and not head[i - 1].isspace():
            return position
    return 0


# -- episodes under free run ---------------------------------------------------
def _left_pad(prompts: list[list[int]], pad: int, device) -> tuple[Tensor, Tensor, Tensor]:
    """(tokens, key_valid, positions), prompts right-aligned."""
    width = max(map(len, prompts))
    tokens = torch.full((len(prompts), width), pad, dtype=torch.long)
    for i, p in enumerate(prompts):
        tokens[i, width - len(p):] = torch.tensor(p)
    lengths = torch.tensor([len(p) for p in prompts])
    key_valid = torch.arange(width)[None] >= (width - lengths)[:, None]
    positions = (torch.arange(width)[None] - (width - lengths)[:, None]).clamp(min=0)
    # Built on the host and moved without a host sync.
    return tuple(to_device(x, device) for x in (tokens, key_valid, positions))


def _answer_steps(lengths: list[int], max_len: int, max_answer: int) -> int:
    """Generation steps of left-padded prompts of ``lengths`` tokens: answer
    token j sits at position last + 1 + j (last = length - 1), so a row has
    room for max_len - 1 - last tokens and stops at its own window end (rows
    run until the roomiest one is done)."""
    if max_answer < 1:
        # Zero steps used to fail on the empty trim's device read; the host-side width needs a step.
        raise ValueError("a rollout takes at least one answer step")
    room = [max_len - n for n in lengths]
    if min(room) < 1:
        raise ValueError(f"a prompt fills the {max_len}-position window")
    return min(max_answer, max(room))


def horizon_stop(horizon: list[int], last: list[int], max_len: int, steps: int) -> int:
    """The answer step at which a horizon rollout's loop ends, from host
    values: row r is done after step j once j + 1 >= horizon[r] or its
    window ends (last[r] + j + 2 >= max_len), both monotone in j, so every
    row is done from max_r min(horizon[r] - 1, max_len - 2 - last[r]) on,
    and the loop stops there or at its last step: the step the device
    loop's per-step ``done.all()`` read finds."""
    return min(steps - 1, max(min(h - 1, max_len - 2 - p) for h, p in zip(horizon, last)))


@dataclass
class EpisodeRollout:
    prompts: list[list[int]]
    prompt_tokens: Tensor  # (B, P) the prompts left-padded with PAD
    prompt_valid: Tensor  # (B, P) their real positions
    prompt_latents: Tensor  # (B, P, k) encoder latents of prompt_tokens (empty for the token arm)
    latents: Tensor  # (B, A, k) generated latents (empty for the token arm)
    means: Tensor
    noise: Tensor
    tokens: Tensor  # (B, A) decoded answer ids, PAD after </answer>
    valid: Tensor
    answers: list[str | None]
    rewards: Tensor
    group: int
    thoughts: Tensor | None = None  # (B, K, dim) a carry model's chain: the state each slot read
    # Free thinking slots (``think``): the K slots before ``</think>`` are the
    # policy's own actions, recorded in place in prompt_latents (latent) or
    # prompt_tokens (token); the latent arm also records their means and noise.
    think: int = 0
    think_means: Tensor | None = None  # (B, K, k)
    think_noise: Tensor | None = None
    text_ids: int | None = None  # the token arm's: free thinking tokens are ids below it


def think_logits(logits: Tensor, text_ids: int) -> Tensor:
    """A free thinking token's logits: text tokens only (a special would
    break the episode's fixed structure). The dtype's minimum rather than
    -inf keeps p log p and the KL finite."""
    return torch.cat([logits[..., :text_ids], torch.full_like(logits[..., text_ids:], torch.finfo(logits.dtype).min)], -1)


def think_columns(width: int, think: int) -> slice:
    """The free thinking slots' columns of a right-aligned prompt of
    ``width`` columns ending ``<think> <slot>*K </think> <answer>``."""
    return slice(width - 2 - think, width - 2)


def grade(answers: list[str | None], gold: list[str]) -> Tensor:
    """Exact match of the parsed answer span against the reference string."""
    return torch.tensor([float(a is not None and a == g) for a, g in zip(answers, gold)])


@torch.no_grad()
def episode_rollout(model, decoder, episodes: Episodes, *, slots: int, max_answer: int = 32, noise_scale: float = 0.0,
                    generator: torch.Generator | None = None, group: int = 1, branch_at: int = 0,
                    prefix: Tensor | None = None, forced: Tensor | None = None, bottleneck: bool = False,
                    think_positions: int | None = None, own_thought_rows: bool = False,
                    noise_at: str = "both", std=None, think: bool = False,
                    decode_generator: torch.Generator | None = None,
                    horizon: Tensor | None = None, think_forced: Tensor | None = None,
                    think_override: Tensor | None = None, thought_noise: bool = True,
                    answer_noise: bool = True, static_kv: bool = False,
                    answer_pairs: bool = False, noise_map=None,
                    hide_thoughts: Tensor | None = None, think_window: int | None = None,
                    shared_thoughts: bool = False, draft_period: int | None = None) -> EpisodeRollout:
    """Free-run each prompt ``group`` times (prompt-major rows): the prompt
    and its forced fences are encoder latents; every later latent is
    mu + s * eps, decoded by ``decoder`` and fed back (its encoding instead,
    under ``bottleneck``), until ``</answer>``. Thinking slots are forced
    SLOT tokens in this version. The scale s is ``noise_scale`` or, given
    ``std`` (``policy.ThoughtStd``), the state-dependent std(h) of the
    predictor state that produced mu: one draw per latent either way.

    Branching: the first ``branch_at`` completion latents are shared per
    prompt (forced to ``prefix`` (B, P, k) when given, P = branch_at), then
    each prompt expands into ``group`` continuations, which differ only in
    the noise from the branch point on. Branching at 0 draws the same noise
    as ``group`` independent runs. ``forced`` (B,) instead forces each row's
    own first ``forced[b]`` completion latents to ``prefix[b]`` (group 1;
    every row keeps at least one free slot).

    ``noise_at`` (a diagnostic of where exploration noise acts): ``both``
    decodes and feeds back z = mu + s * eps (the policy); ``decode``
    decodes z but feeds back mu; ``feed`` decodes mu but feeds back z.
    ``latents`` records the fed latent.

    ``think``: the ``slots`` thinking slots are free latent actions instead
    of forced SLOT encodings. Each is drawn as an answer latent is (one draw
    of mu + s * eps from the state before it) and fed back, never decoded;
    the closing ``</think> <answer>`` stay forced encoder latents (the
    encoder reads tokens, and the slots' tokens stay SLOT). Every row thinks
    on its own, so the group expands before the first slot. The drawn
    thoughts fill the slots' columns of ``prompt_latents``; their means
    and noise are ``think_means`` and ``think_noise``. Every forced latent
    (prompt and closers) is the encoding of the prompt without the slots,
    exactly as the zero-slot run encodes it: the encoder never reads the
    SLOT token, which a model pretrained without slots never trained.

    ``decode_generator``: each answer latent's token is drawn from the
    decoder's softmax at z (a categorical decoder policy) on this stream,
    instead of its argmax. The Gaussian draws stay on ``generator``, so they
    are the argmax run's draw for draw.

    Thought ablations (``think``; ``think_necessity.py``): ``think_override``
    (slots,) bool marks the slots fed ``think_forced`` (rows, slots, k)
    instead of the drawn thought; the later slots and the answer follow the
    policy from the changed state. ``thought_noise`` False feeds each free
    thought's mean; ``answer_noise`` False each free answer latent's mean
    (decoded and fed back as z is; a sampled decoder still draws its token). Either way every Gaussian draw is still taken from
    ``generator``, so the answer draws stay the control's, draw for draw
    (common random numbers).

    ``static_kv``: one-latent steps replay CUDA graphs over static caches
    (``decode.StaticDecoder``; the eager kernels at the eager shapes, so the
    eager result) instead of growing dict caches. Opt-in, for rl.py
    (``TextEnv.static_kv``); a branch point past step 0 keeps dict caches.

    ``answer_pairs`` (free thinking, an even ``group``): rows 2b and 2b + 1
    of each prompt share every answer step's Gaussian draw (common random
    numbers, ``maxrl.paired_maxrl_coefficients``); their thoughts are drawn
    independently, so each row is still marginally a policy draw. A horizon
    run's pair shares its horizon.

    ``noise_map`` (a frozen-weight diagnostic, ``noise_geometry_probe``): (kind, mu, scale, eps) -> z
    replaces mu + s * eps at free thoughts (kind "thought") and answer latents (kind "answer"), fresh
    per step; ``think_means`` and ``noise`` keep mu and eps, so such a run has no replayable score.

    ``hide_thoughts`` (slots,) bool (a frozen-weight diagnostic, ``think_attribution_probe``): the closers
    and answer latents attend to none of the marked thoughts' keys. All of them hidden with
    ``think_positions`` 0, which puts the closers at their zero-slot positions, is the zero-slot run.

    ``own_thought_rows``: each thought at its own table row (``model.own_thought_positions``);
    ``think_positions`` then says only where the later columns sit.

    ``think_window``: a fixed workspace (``model.workspace_keep``): free thoughts in ring positions, every
    query reading the prompt and only the last ``think_window`` thoughts. Over dict caches, evicting each
    key that leaves, so a query's cost does not grow with the thought count. With ``think_window`` = ``slots`` it is the plain run.

    ``draft_period`` (``drafts.DraftLayout``): each period's first two thinking slots feed the forced closers'
    encodings instead of a drawn thought, so the free latents after them read as answer attempts.

    ``horizon`` (rows,): each row instead runs exactly its own number of
    answer slots (within its window), whatever is decoded, as the exact
    token marginal needs (``marginal.py``: z is fed back, not the token, so
    the latents never depend on a decoded token). ``tokens`` then records
    the argmax at each z, a post hoc projection that ends nothing, and
    ``rewards`` grade that projection."""
    if model.training or decoder.training:
        raise ValueError("rollout runs the latent model and decoder in eval mode")
    if noise_at not in ("both", "decode", "feed"):
        raise ValueError("noise_at is both, decode or feed")
    if std is not None and noise_scale:
        raise ValueError("the scale is either fixed (noise_scale) or state-dependent (std), not both")
    noisy = std is not None or bool(noise_scale)
    device, vocab = next(model.parameters()).device, episodes.vocab
    think = think and slots > 0
    if think and (branch_at or prefix is not None or forced is not None or bottleneck or noise_at != "both"):
        raise ValueError("free thinking slots take no branching, forcing, bottleneck or noise_at diagnostic")
    if (decode_generator is not None or horizon is not None) and (
            branch_at or prefix is not None or forced is not None or bottleneck or noise_at != "both"):
        raise ValueError("a sampled decoder or a horizon takes no branching, forcing, bottleneck or noise_at "
                         "diagnostic")
    if not answer_noise and (std is None and not noise_scale or noise_at != "both" or forced is not None
                             or prefix is not None):
        raise ValueError("answer_noise False removes the policy's answer noise: a noisy run without diagnostics")
    if (think_override is not None or not thought_noise) and not think:
        raise ValueError("the thought ablations act on free thinking slots")
    if (think_override is None) != (think_forced is None):
        raise ValueError("think_override marks the slots think_forced feeds: both or neither")
    if think_override is not None and (think_override.shape != (slots,) or think_forced.shape[1] != slots):
        raise ValueError("think_override holds one flag per slot, think_forced one latent per row and slot")
    if shared_thoughts and (thought_noise or (think_override is not None and think_forced.shape[0] != len(episodes)) or noise_map is not None or think_window is not None):
        raise ValueError("shared thoughts are a group's noise-free thoughts, run once for its prompt")
    if think_window is not None and (not think or static_kv or hide_thoughts is not None
                                     or think_positions != think_window or not 1 <= think_window <= slots):
        raise ValueError("a workspace of free thoughts runs over dict caches, at think_positions = think_window")
    if hide_thoughts is not None and (not think or static_kv or hide_thoughts.shape != (slots,)):
        raise ValueError("hide_thoughts marks free thinking slots, over dict caches")
    if decode_generator is not None and horizon is not None:
        raise ValueError("a horizon run decodes no tokens: its reward is the token marginal")
    if horizon is not None and horizon.shape != (len(episodes) * group,):
        raise ValueError("horizon holds one slot count per row (prompt-major, group per prompt)")
    if answer_pairs and not (think and noisy and group % 2 == 0 and noise_at == "both"):
        raise ValueError("paired answer noise pairs rows of an even group whose noisy thoughts are their own")
    if answer_pairs and horizon is not None and bool((horizon.view(-1, 2)[:, 0] != horizon.view(-1, 2)[:, 1]).any()):
        raise ValueError("a pair sharing its answer noise shares its horizon")
    if forced is not None and (prefix is None or group != 1 or branch_at):
        raise ValueError("per-row forcing takes a prefix, group 1 and no branch point")
    if prefix is not None and forced is None:
        branch_at = prefix.shape[1]
    base = [episodes.prompt(i, slots) for i in range(len(episodes))]
    gold = [a for a in episodes.answers for _ in range(group)]
    tokens, key_valid, positions = _left_pad(base, vocab.pad, device)
    batch, width = tokens.shape
    if think:
        # The slot columns, checked on the host before the copy.
        cols = think_columns(width, slots)
        if any(len(p) < width - cols.start or p[len(p) - width + cols.start:len(p) - width + cols.stop]
               != [vocab.slot] * slots for p in base):
            raise ValueError("thinking prompts end in the slots and their two closing tokens")
        tokens, key_valid, positions = (x.repeat_interleave(group, 0) for x in (tokens, key_valid, positions))
        if hasattr(model.predictor.blocks[0], "gate_w"):
            model.predictor.read_after(cols)
        if think_window is not None:
            positions = workspace_positions(positions, cols, think_window)
        elif think_positions is not None and think_positions != slots:
            positions = compress_thought_positions(positions, cols, think_positions)
        if own_thought_rows:
            positions = own_thought_positions(positions, cols, model.cfg.max_len)
    elif hasattr(model.predictor.blocks[0], "gate_w"):
        model.predictor.read_after(None)
    prompt_tokens, prompt_valid = tokens, key_valid
    # A row's room is counted in positions: its slots beyond the positions they share take none.
    extra = slots - think_positions if think and think_positions is not None else 0
    steps = _answer_steps([len(p) - extra for p in base], model.cfg.max_len, max_answer)
    # A horizon run's last step, from the host (``horizon_stop``): the loop reads no ``done``.
    stop = None if horizon is None else horizon_stop(
        horizon.tolist(), [len(p) - 1 - extra for p in base for _ in range(group)], model.cfg.max_len, steps)
    if not 0 <= branch_at < steps:
        raise ValueError("branch point must precede the last answer slot")
    free_at = branch_at
    if forced is not None:
        room = (model.cfg.max_len - positions[:, -1] - 1).clamp(max=max_answer)
        if bool((forced < 0).any() or (forced >= room).any()) or prefix.shape[1] < int(forced.max()):
            raise ValueError("each row's forced latents must precede its last answer slot")
        free_at = int(forced.max())
    caches = model.new_caches()
    # One-latent steps run on static caches (``decode.StaticDecoder``, a CUDA graph replay each) unless
    # the loop expands its rows mid-run (a branch point past step 0), which dict caches serve.
    static = static_kv and branch_at <= 0
    columns = tokens.shape[1] + steps - 1  # the prompt's, then every answer step's but the last
    dec = None
    if think:
        # A group's rows hold one prompt: encode it and run its head once, for the group.
        plain = model.encode(torch.cat([tokens[:: group, :cols.start], tokens[:: group, cols.stop:]], 1))
        plain = plain.repeat_interleave(group, 0)
        e = torch.cat([plain[:, :cols.start], plain.new_zeros(plain.shape[0], slots, plain.shape[-1]),
                       plain[:, cols.start:]], 1)
    else:
        e = model.encode(tokens)
    prompt_latents = e.float()
    k = e.shape[-1]
    think_means = think_noise = None
    if not think:
        mu, h = model.predict(e, caches=caches, positions=positions, mask=padded_mask(key_valid))
        rows = batch
    else:
        rows = batch * group
        think_means, think_noise = (torch.zeros(rows, slots, k, device=device) for _ in range(2))
        head = cols.start
        mu, h = model.predict(e[:: group, :head], caches=caches, positions=positions[:: group, :head],
                              mask=padded_mask(key_valid[:: group, :head]))
        # Shared thoughts: the whole thinking run stays per prompt and expands at its end.
        share = group if shared_thoughts else 1
        expand = group // share
        mu, h = mu[:, -1:].repeat_interleave(expand, 0), h[:, -1:].repeat_interleave(expand, 0)
        for cache in caches:
            cache["k"], cache["v"] = cache["k"].repeat_interleave(expand, 0), cache["v"].repeat_interleave(expand, 0)
        if static:
            dec = static_decoder(model, rows // share, columns, kept=2 if shared_thoughts else KEPT_DECODERS)
            dec.load(caches, key_valid[:: share, :head])
        for s, t in enumerate(range(cols.start, cols.stop)):
            mu, h = mu[:, -1].float(), h[:, -1]
            scale = noise_scale if std is None else std(h)
            eps = torch.randn(rows, k, device=device, generator=generator) if noisy and not shared_thoughts else \
                torch.zeros(rows // share, k, device=device)
            z = mu + scale * eps if thought_noise else mu
            if noise_map is not None:
                z = noise_map("thought", mu, scale, eps)
            if think_override is not None and bool(think_override[s]):
                z = think_forced[:, s].float()
            if draft_period is not None and s % draft_period < 2:
                z = plain[:: share, cols.start + s % draft_period].float()
            prompt_latents[:, t], think_means[:, s] = z.repeat_interleave(share, 0), mu.repeat_interleave(share, 0)
            think_noise[:, s] = eps.repeat_interleave(share, 0)
            if dec is not None:
                mu, h = dec.step(z[:, None], positions[:: share, t:t + 1])
            else:
                live = t + 1 if think_window is None else cols.start + min(s + 1, think_window)
                mu, h = model.predict(z[:, None], caches=caches, positions=positions[:: share, t:t + 1],
                                      mask=key_valid[:: share, None, None, :live])
                if think_window is not None and think_window - 1 <= s < slots - 1:
                    # The oldest thought leaves the workspace: no later query reads its key.
                    for cache in caches:
                        cache["k"], cache["v"] = (torch.cat([x[:, :, :cols.start], x[:, :, cols.start + 1:]], 2)
                                                  for x in (cache["k"], cache["v"]))
        if shared_thoughts:
            if dec is not None:
                caches = [{"k": kb[:, :, :dec.filled], "v": vb[:, :, :dec.filled]} for kb, vb in zip(dec.k, dec.v)]
            for cache in caches:
                cache["k"], cache["v"] = cache["k"].repeat_interleave(share, 0), cache["v"].repeat_interleave(share, 0)
            if dec is not None:
                dec = static_decoder(model, rows, columns, kept=2)
                dec.load(caches, key_valid[:, :cols.stop])
        tail = slice(cols.stop, width)
        if hide_thoughts is not None:
            key_valid = key_valid.clone()
            key_valid[:, cols] &= ~hide_thoughts
        tail_rows = tail
        if think_window is not None:
            key_valid = torch.cat([key_valid[:, :cols.start + think_window], key_valid[:, cols.stop:]], 1)
            tail_rows = slice(cols.start + think_window, key_valid.shape[1])
        if dec is not None:
            mu, h = dec.chunk(e[:, tail], positions[:, tail], padded_mask(key_valid)[:, :, tail], key_valid[:, tail])
        else:
            mu, h = model.predict(e[:, tail], caches=caches, positions=positions[:, tail],
                                  mask=padded_mask(key_valid)[:, :, tail_rows])
        group, branch_at = 1, -1  # already expanded: the answer loop never branches
    mu, h = mu[:, -1].float(), h[:, -1]
    latents, means, noise = (torch.zeros(rows, steps, k, device=device) for _ in range(3))
    out = torch.full((rows, steps), vocab.pad, dtype=torch.long, device=device)
    valid = torch.zeros(rows, steps, dtype=torch.bool, device=device)
    done = torch.zeros(rows, dtype=torch.bool, device=device)
    history, window = tokens, model.cfg.encoder_window
    last = positions[:, -1]
    for j in range(steps):
        if j == branch_at and group > 1:
            def rep(x):
                return x.repeat_interleave(group, 0)

            for cache in caches:
                cache["k"], cache["v"] = rep(cache["k"]), rep(cache["v"])
            mu, h, done, history, key_valid, last = rep(mu), rep(h), rep(done), rep(history), rep(key_valid), rep(last)
            latents, means, noise, out, valid = rep(latents), rep(means), rep(noise), rep(out), rep(valid)
            rows = batch * group
        scale = noise_scale if std is None else std(h)
        if forced is not None:
            hold = (j < forced)[:, None]
            eps = torch.randn(rows, k, device=device, generator=generator) if noisy else \
                torch.zeros(rows, k, device=device)
            eps = eps.masked_fill(hold, 0)
            z = torch.where(hold, prefix[:, min(j, prefix.shape[1] - 1)].float(), mu + scale * eps)
            fed = torch.where(hold, z, mu) if noise_at == "decode" else z
        elif prefix is not None and j < branch_at:
            eps = torch.zeros(rows, k, device=device)
            z = prefix[:, j].float()
            fed = z
        elif answer_pairs:
            eps = torch.randn(rows // 2, k, device=device, generator=generator).repeat_interleave(2, 0)
            z = mu + scale * eps if answer_noise else mu
            fed = z
        else:
            eps = torch.randn(rows, k, device=device, generator=generator) if noisy else \
                torch.zeros(rows, k, device=device)
            z = mu + scale * eps if answer_noise else mu
            if noise_map is not None:
                z = noise_map("answer", mu, scale, eps)
            fed = mu if noise_at == "decode" else z
        latents[:, j], means[:, j], noise[:, j] = fed, mu, eps
        # Under ``feed`` free slots decode mu; per-row forced slots decode their own latent.
        if decode_generator is not None:
            token = torch.multinomial(decoder(z).float().softmax(-1), 1, generator=decode_generator)[:, 0]
        else:
            token = decoder((torch.where(hold, z, mu) if forced is not None else mu) if noise_at == "feed"
                            else z).argmax(-1)
        out[:, j] = torch.where(done, torch.full_like(token, vocab.pad), token)
        valid[:, j] = ~done
        ended = j + 1 >= horizon if horizon is not None else token == vocab.end_answer
        done = done | ended | (last + j + 2 >= model.cfg.max_len)
        if j == steps - 1 or (j >= free_at and (j == stop if stop is not None else bool(done.all()))):
            break
        if bottleneck:
            history = torch.cat([history, token[:, None]], 1)
            fed = model.encode(history[:, -window:])[:, -1].float()
        step_positions = (last + j + 1).clamp(max=model.cfg.max_len - 1)[:, None]
        if static:
            if dec is None:  # the prompt was prefilled into the dict caches (and expanded at step 0)
                dec = static_decoder(model, rows, columns)
                dec.load(caches, key_valid)
            mu, h = dec.step(fed[:, None], step_positions)
        else:
            key_valid = torch.cat([key_valid, torch.ones(rows, 1, dtype=torch.bool, device=device)], 1)
            mu, h = model.predict(fed[:, None], caches=caches, positions=step_positions,
                                  mask=key_valid[:, None, None, :])
        mu, h = mu[:, 0].float(), h[:, 0]
    # Free from step 0, the loop stops at the first step after which every row is done (or its last):
    # every column through j holds a valid slot and none after it, so the trim needs no device read.
    width = j + 1 if free_at == 0 else int(valid.any(0).nonzero().max()) + 1
    out, valid = out[:, :width], valid[:, :width]
    answers = [parse_answer(vocab, r) for r in out.cpu().tolist()]
    per = rows // batch

    def rep_prompts(x):
        return x if x.shape[0] == rows else x.repeat_interleave(per, 0)

    return EpisodeRollout([p for p in base for _ in range(per)], rep_prompts(prompt_tokens), rep_prompts(prompt_valid),
                          rep_prompts(prompt_latents), latents[:, :width], means[:, :width], noise[:, :width], out,
                          valid, answers, to_device(grade(answers, gold), device), per,
                          think=slots if think else 0, think_means=think_means, think_noise=think_noise)


CARRY_ABLATIONS = ("none", "zero", "mean", "foreign")


def _carry_chain(lm, tokens: Tensor, key_valid: Tensor, positions: Tensor, head: int, slots: int,
                 fed: Tensor | None = None) -> tuple[list[dict], Tensor]:
    """Run the prefix through ``<think>`` and the ``slots`` slots after it
    into fresh caches; slot k reads the hidden state before it, or
    ``fed[:, k]`` given. Returns the caches and the (B, K, dim) states the
    chain produced before each slot (each slot's own reading, unless fed)."""
    caches = [{} for _ in lm.body.blocks]
    h = lm.hidden(tokens[:, :head], caches=caches, positions=positions[:, :head],
                  mask=padded_mask(key_valid[:, :head]))[:, -1:]
    states = []
    for k, t in enumerate(range(head, head + slots)):
        states.append(h)
        h = lm.hidden(tokens[:, t:t + 1], caches=caches, positions=positions[:, t:t + 1],
                      mask=key_valid[:, None, None, :t + 1], carried=h if fed is None else fed[:, k:k + 1])
    return caches, torch.cat(states, 1)


@torch.no_grad()
def token_episode_rollout(lm, episodes: Episodes, *, slots: int, max_answer: int = 32, temperature: float = 0.0,
                          generator: torch.Generator | None = None, group: int = 1,
                          carry_ablation: str = "none", think: bool = False) -> EpisodeRollout:
    """The token control's free run (temperature 0 is greedy).

    A carry model (``lm.carries``) runs its ``slots`` thinking slots one at
    a time, each reading the hidden state before it, as its full-sequence
    forward resolves them; the states each slot read are ``thoughts``.
    ``carry_ablation`` tests what the chain carries, each slot reading
    instead:
    - ``zero``: no state (the pause-slot input; off-distribution for the
      carry, whose input has a nonzero mean);
    - ``mean``: the panel's mean clean-chain state at the same slot (the
      chain's prompt-independent content, on distribution);
    - ``foreign``: the clean-chain state of the previous prompt (row
      i - group, cyclically; a panel sorted by module makes it mostly a
      same-module prompt) at the same slot: on-distribution content about
      the wrong problem.
    The ablated rollouts record the clean chain's states.

    ``think``: the ``slots`` thinking slots are free token actions instead
    of forced SLOT tokens, sampled (greedy at temperature 0) from the
    policy restricted to text tokens (``think_logits``), one per slot,
    before the forced ``</think> <answer>``. They are written in place into
    ``prompt_tokens``."""
    if lm.training:
        raise ValueError("token rollout runs in eval mode")
    carry = getattr(lm, "carries", False) and slots > 0
    if carry_ablation not in CARRY_ABLATIONS or (carry_ablation != "none" and not carry):
        raise ValueError("carry ablations are for a carry model's thinking slots")
    think = think and slots > 0
    if think and carry:
        raise ValueError("free thinking tokens replace the slots a carry model reads")
    device, vocab = next(lm.parameters()).device, episodes.vocab
    prompts = [episodes.prompt(i, slots) for i in range(len(episodes)) for _ in range(group)]
    gold = [a for a in episodes.answers for _ in range(group)]
    tokens, key_valid, positions = _left_pad(prompts, vocab.pad, device)
    prompt_tokens, prompt_valid = tokens, key_valid
    rows = tokens.shape[0]
    max_len = lm.body.pos.shape[0]
    steps = _answer_steps([len(p) for p in prompts], max_len, max_answer)
    thoughts = None

    def draw(logits: Tensor) -> Tensor:
        if temperature == 0:
            return logits.argmax(-1)
        return torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)[:, 0]

    if think:
        cols = think_columns(tokens.shape[1], slots)
        if not (tokens[:, cols] == vocab.slot).all():
            raise ValueError("thinking prompts end in the slots and their two closing tokens")
        caches = [{} for _ in lm.body.blocks]
        head = cols.start
        logits = lm(tokens[:, :head], caches=caches, positions=positions[:, :head],
                    mask=padded_mask(key_valid[:, :head]))[:, -1].float()
        for t in range(cols.start, cols.stop):
            tokens[:, t] = draw(think_logits(logits, vocab.text_ids))
            logits = lm(tokens[:, t:t + 1], caches=caches, positions=positions[:, t:t + 1],
                        mask=key_valid[:, None, None, :t + 1])[:, -1].float()
        tail = slice(cols.stop, tokens.shape[1])
        logits = lm(tokens[:, tail], caches=caches, positions=positions[:, tail],
                    mask=padded_mask(key_valid)[:, :, tail])[:, -1].float()
    elif not carry:
        caches = [{} for _ in lm.body.blocks]
        logits = lm(tokens, caches=caches, positions=positions, mask=padded_mask(key_valid))[:, -1].float()
    else:
        # Prompts end <think> <slot>*K </think> <answer> (left-padded, so
        # aligned): the prefix through <think>, the chain, then the two closers.
        head = tokens.shape[1] - slots - 2
        if not (tokens[:, head:head + slots] == vocab.slot).all():
            raise ValueError("carry prompts end in the thinking slots and their two closing tokens")
        caches, thoughts = _carry_chain(lm, tokens, key_valid, positions, head, slots)
        if carry_ablation != "none":
            fed = {"zero": lambda: torch.zeros_like(thoughts),
                   "mean": lambda: thoughts.mean(0, keepdim=True).expand_as(thoughts),
                   "foreign": lambda: thoughts.roll(group, 0)}[carry_ablation]()
            caches, _ = _carry_chain(lm, tokens, key_valid, positions, head, slots, fed)
        tail = slice(head + slots, tokens.shape[1])
        logits = lm(tokens[:, tail], caches=caches, positions=positions[:, tail],
                    mask=padded_mask(key_valid)[:, :, tail])[:, -1].float()
    out = torch.full((rows, steps), vocab.pad, dtype=torch.long, device=device)
    valid = torch.zeros(rows, steps, dtype=torch.bool, device=device)
    done = torch.zeros(rows, dtype=torch.bool, device=device)
    last = positions[:, -1]
    for j in range(steps):
        token = draw(logits)
        out[:, j] = torch.where(done, torch.full_like(token, vocab.pad), token)
        valid[:, j] = ~done
        done = done | (token == vocab.end_answer) | (last + j + 2 >= max_len)
        if j == steps - 1 or bool(done.all()):
            break
        key_valid = torch.cat([key_valid, torch.ones(rows, 1, dtype=torch.bool, device=device)], 1)
        logits = lm(token[:, None], caches=caches, positions=(last + j + 1).clamp(max=max_len - 1)[:, None],
                    mask=key_valid[:, None, None, :])[:, 0].float()
    width = j + 1  # as the latent run's: the loop stops at the first all-done step (or its last)
    out, valid = out[:, :width], valid[:, :width]
    answers = [parse_answer(vocab, r) for r in out.cpu().tolist()]
    empty = torch.zeros(rows, width, 0, device=device)
    return EpisodeRollout(prompts, prompt_tokens, prompt_valid, torch.zeros(rows, prompt_tokens.shape[1], 0, device=device),
                          empty, empty, empty, out, valid, answers, to_device(grade(answers, gold), device), group,
                          thoughts,
                          think=slots if think else 0, text_ids=vocab.text_ids)


# -- benches -------------------------------------------------------------------
def _answer_stats(run: EpisodeRollout, episodes: Episodes, prefix: str) -> dict[str, float]:
    rewards = run.rewards.view(-1, run.group).float().cpu()
    out = {f"{prefix}/accuracy": float(rewards.mean()),
           f"{prefix}/valid": sum(a is not None for a in run.answers) / len(run.answers),
           f"{prefix}/length": float(run.valid.sum(1).float().mean())}
    modules = np.array(episodes.modules)
    for module in sorted(set(episodes.modules)):
        out[f"{prefix}_module/{module}"] = float(rewards[torch.from_numpy(modules == module)].mean())
    return out


def _groups(run: EpisodeRollout, prefix: str) -> dict[str, float]:
    r = run.rewards.view(-1, run.group).float()
    mean = r.mean(1)
    return {f"{prefix}/accuracy": float(r.mean()), f"{prefix}/mixed": float(((mean > 0) & (mean < 1)).float().mean()),
            f"{prefix}/any": float((mean > 0).float().mean()), f"{prefix}/valid":
            sum(a is not None for a in run.answers) / len(run.answers)}


def _rows(run: EpisodeRollout, episodes: Episodes, panel: str, samples: int) -> list[dict]:
    return [{"panel": panel, "module": episodes.modules[i // run.group], "question": episodes.questions[i // run.group],
             "target": episodes.answers[i // run.group], "reward": float(run.rewards[i]),
             "text": episodes.vocab.render(run.tokens[i][run.valid[i]].tolist())}
            for i in range(0, min(samples * run.group, len(run.rewards)), run.group)]


@torch.no_grad()
def text_latent_bench(model, decoders: dict, corpus: TextCorpus, *, per_module: int = 32, group: int = 8,
                      group_prompts: int = 64, scales=(0.1, 0.2, 0.4), seed: int = 0, samples: int = 4,
                      split: str = "dev") -> tuple[dict[str, float], list[dict]]:
    """DeepMind free runs on a fixed per-module ``split`` panel through each
    decoder (``{prefix: decoder}``): mean-latent accuracy (overall, per
    module, valid answers), the token-bottleneck control, and noisy groups."""
    model.eval()
    episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(per_module, seed)
    grouped = episodes.select(np.random.default_rng(seed + 1).permutation(len(episodes))[:group_prompts])
    out, rows = {}, []
    for prefix, decoder in decoders.items():
        decoder.eval()
        mean = episode_rollout(model, decoder, episodes, slots=corpus.slots)
        out.update(_answer_stats(mean, episodes, f"{prefix}free_mean"))
        tight = episode_rollout(model, decoder, episodes, slots=corpus.slots, bottleneck=True)
        out.update(_answer_stats(tight, episodes, f"{prefix}free_bottleneck"))
        out[f"{prefix}free_bottleneck/gap"] = out[f"{prefix}free_mean/accuracy"] - out[f"{prefix}free_bottleneck/accuracy"]
        rows += _rows(mean, episodes, f"{prefix}free_mean", samples)
        for scale in scales:
            run = episode_rollout(model, decoder, grouped, slots=corpus.slots, noise_scale=scale, group=group,
                                  generator=torch.Generator(device=next(model.parameters()).device).manual_seed(seed + 3))
            out.update(_groups(run, f"{prefix}free_s{scale:g}"))
            rows += _rows(run, grouped, f"{prefix}free_s{scale:g}", 1)
    return out, rows


@torch.no_grad()
def text_token_bench(lm, corpus: TextCorpus, *, per_module: int = 32, group: int = 8, group_prompts: int = 64,
                     seed: int = 0, samples: int = 4, split: str = "dev") -> tuple[dict[str, float], list[dict]]:
    lm.eval()
    episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(per_module, seed)
    grouped = episodes.select(np.random.default_rng(seed + 1).permutation(len(episodes))[:group_prompts])
    greedy = token_episode_rollout(lm, episodes, slots=corpus.slots)
    out = _answer_stats(greedy, episodes, "greedy")
    rows = _rows(greedy, episodes, "greedy", samples)
    sampled = token_episode_rollout(lm, grouped, slots=corpus.slots, temperature=1.0, group=group,
                                    generator=torch.Generator(device=next(lm.parameters()).device).manual_seed(seed + 3))
    out.update(_groups(sampled, "sampled_t1"))
    rows += _rows(sampled, grouped, "sampled_t1", 1)
    return out, rows
