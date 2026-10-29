"""Build the immutable byte-level pretraining corpus for the latent-JEPA model.

Output directory (refused if it already exists; built in a sibling
``<name>.partial`` directory and renamed into place at the end):

- ``web_train.npy`` / ``web_val.npy``: 1-D uint16 streams of documents, each
  ``[EOT] + utf8(text)`` (vocabulary from ``postraining.latent_jepa.vocab``).
  Sources are FineMath-4+, OpenWebMath and FineWeb-Edu (dedup) parquet
  ``text`` columns. Every source is read in a seeded shuffled document order;
  the first documents of that order fill the source's validation budget and the
  following ones fill its training budget, so the splits are disjoint by
  construction. Documents of all sources are then interleaved in a seeded
  order so the stream is mixed rather than blocked.
- ``dm.parquet``: DeepMind mathematics_dataset episodes with ``train`` / ``dev``
  (from ``train-easy``) and ``sealed`` (from ``interpolate``) splits.
- ``manifest.json``: inputs with SHA-256, seeds, budgets, counts, dedupe and
  decontamination rules and counts, length statistics, and output hashes.

Web documents are decontaminated against every sealed and dev question: a
document is dropped when it contains a ``window``-byte substring of such a
question (or, for questions of ``min_short``..``window - 1`` bytes, the whole
question). Matching uses a vectorised polynomial hash over uint64 with
wraparound, a bitmap prefilter, and an exact byte comparison of every hash hit.

    python -m postraining.latent_jepa.build_corpus \\
        --out data/datasets/latent_bytes_mathmix_v1
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from postraining.latent_jepa import vocab
from scripts.build_deepmind_eval_set import module_pairs
from scripts.build_math_mix_dataset import DEEPMIND_EASY_MODULES

SCHEMA = "latent_jepa_byte_corpus/v1"
SPLITS = ("train", "dev", "sealed")
PERCENTILES = (50.0, 90.0, 99.0, 99.9, 100.0)
# Episode = EOT + question + THINK + SLOT*K + END_THINK + ANSWER + answer + END_ANSWER
# (``text.episode_ids``); the recorded lengths are at K = 0 slots.
EPISODE_OVERHEAD = 5

# Odd 64-bit multiplier of the polynomial hash (odd, so invertible mod 2**64).
HASH_BASE = 0x9E3779B97F4A7C15
HASH_BASE_INV = pow(HASH_BASE, -1, 1 << 64)
PREFILTER_BITS = 28
GEN_PREFILTER_BITS = 24

assert len(DEEPMIND_EASY_MODULES) == 18 and len(set(DEEPMIND_EASY_MODULES)) == 18


def _repo_root() -> Path:
    """Main checkout (shared data lives there even when run from a worktree)."""
    here = Path(__file__).resolve().parent
    common = subprocess.run(
        ["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return Path(common).parent


def _git_head() -> str:
    here = Path(__file__).resolve().parent
    return subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


def stable_int(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16], 16)


def rng_for(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stable_int(tag)]))


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def problem_id(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8", errors="strict")).hexdigest()


def is_dev(pid: str, modulus: int) -> bool:
    return int(pid[:8], 16) % modulus == 0


def percentiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"count": 0}
    out = {f"p{q:g}": float(np.percentile(values, q)) for q in PERCENTILES}
    out["count"] = int(values.size)
    out["max"] = int(values.max())
    out["mean"] = float(values.mean())
    return out


class Log:
    def __init__(self) -> None:
        self.start = time.monotonic()

    def __call__(self, message: str) -> None:
        print(f"[{time.monotonic() - self.start:8.1f}s] {message}", flush=True)


# --------------------------------------------------------------------------- #
# Polynomial window hashing and decontamination
# --------------------------------------------------------------------------- #


class _Powers:
    """``HASH_BASE**t`` and its inverse powers mod 2**64, grown on demand."""

    def __init__(self) -> None:
        self.pow = np.ones(1, dtype=np.uint64)
        self.inv = np.ones(1, dtype=np.uint64)

    def ensure(self, n: int) -> None:
        if self.pow.size >= n:
            return
        size = max(n, 2 * self.pow.size)
        with np.errstate(over="ignore"):
            self.pow = np.cumprod(np.full(size, HASH_BASE, dtype=np.uint64), dtype=np.uint64)
            self.inv = np.cumprod(np.full(size, HASH_BASE_INV, dtype=np.uint64), dtype=np.uint64)
        # cumprod yields B**1..B**size; shift to B**0..B**(size-1).
        self.pow = np.concatenate([np.ones(1, np.uint64), self.pow[:-1]])
        self.inv = np.concatenate([np.ones(1, np.uint64), self.inv[:-1]])


_POWERS = _Powers()


def prefix_sums(data: np.ndarray) -> np.ndarray:
    """``S[k] = sum_{t<k} data[t] * B**t`` (mod 2**64), length ``len(data)+1``."""
    n = data.size
    _POWERS.ensure(n)
    out = np.zeros(n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        np.cumsum(data.astype(np.uint64) * _POWERS.pow[:n], out=out[1:])
    return out


def window_hashes(data: np.ndarray, width: int, sums: np.ndarray | None = None) -> np.ndarray:
    """Hash of every ``width``-byte window: ``h[i] = sum_j data[i+j] * B**j``.

    Computed as ``(S[i+width] - S[i]) * B**-i`` so each window costs O(1) and
    the value depends only on the window's bytes, not its position.
    """
    n = data.size
    if n < width:
        return np.zeros(0, dtype=np.uint64)
    if sums is None:
        sums = prefix_sums(data)
    _POWERS.ensure(n)
    with np.errstate(over="ignore"):
        return (sums[width:] - sums[:-width]) * _POWERS.inv[: n - width + 1]


def bytes_hash(text: bytes) -> int:
    """Reference scalar implementation of ``window_hashes`` for one window."""
    mask = (1 << 64) - 1
    return sum(b * pow(HASH_BASE, j, 1 << 64) for j, b in enumerate(text)) & mask


def _concat(chunks: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.fromiter((len(c) for c in chunks), dtype=np.int64, count=len(chunks))
    starts = np.zeros(len(chunks) + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:])
    return np.frombuffer(b"".join(chunks), dtype=np.uint8), starts


@dataclasses.dataclass
class _WidthTable:
    keys: np.ndarray        # sorted unique window hashes
    reps: np.ndarray        # (n, width) uint8 bytes of each key's window
    qcount: np.ndarray      # distinct questions containing that window


def _question_windows(data: np.ndarray, starts: np.ndarray, width: int):
    """(hash, position, question id) of every window inside one question."""
    hashes = window_hashes(data, width)
    pos = np.arange(hashes.size, dtype=np.int64)
    qid = np.searchsorted(starts, pos, side="right") - 1
    valid = pos + width <= starts[qid + 1]
    return hashes[valid], pos[valid], qid[valid]


def _width_table(data: np.ndarray, starts: np.ndarray, width: int) -> tuple[_WidthTable, tuple]:
    hashes, pos, qid = _question_windows(data, starts, width)
    # Distinct (hash, question) pairs, then questions per hash.
    order = np.lexsort((qid, hashes))
    hashes, pos, qid = hashes[order], pos[order], qid[order]
    first_pair = np.ones(hashes.size, dtype=bool)
    first_pair[1:] = (hashes[1:] != hashes[:-1]) | (qid[1:] != qid[:-1])
    keys, first, qcount = np.unique(hashes[first_pair], return_index=True, return_counts=True)
    offsets = np.arange(width, dtype=np.int64)
    reps = data[pos[first_pair][first][:, None] + offsets]
    # Fail closed on a 64-bit collision between distinct protected windows.
    group = np.searchsorted(keys, hashes)
    for lo in range(0, hashes.size, 1 << 20):
        sl = slice(lo, lo + (1 << 20))
        if not np.array_equal(data[pos[sl, None] + offsets], reps[group[sl]]):
            raise RuntimeError(f"64-bit hash collision among protected {width}-byte windows")
    table = _WidthTable(keys=keys, reps=reps, qcount=qcount.astype(np.int64))
    return table, (hashes, pos, qid, group)


def _prefilter(keys: np.ndarray, bits: int) -> np.ndarray:
    table = np.zeros(1 << bits, dtype=bool)
    table[keys >> np.uint64(64 - bits)] = True
    return table


def _lookup(table: _WidthTable, prefilter: np.ndarray, hashes: np.ndarray, data: np.ndarray,
            starts: np.ndarray, width: int, stats: collections.Counter, tag: str):
    """Positions, key slots and documents of exact window hits inside one document."""
    bits = int(np.log2(prefilter.size))
    cand = np.flatnonzero(prefilter[hashes >> np.uint64(64 - bits)])
    h = hashes[cand]
    slot = np.minimum(np.searchsorted(table.keys, h), max(table.keys.size - 1, 0))
    hit = table.keys[slot] == h if table.keys.size else np.zeros(cand.size, dtype=bool)
    cand, slot = cand[hit], slot[hit]
    doc = np.searchsorted(starts, cand, side="right") - 1
    inside = cand + width <= starts[doc + 1]
    cand, slot, doc = cand[inside], slot[inside], doc[inside]
    exact = (data[cand[:, None] + np.arange(width, dtype=np.int64)] == table.reps[slot]).all(axis=1)
    stats[f"{tag}_hash_hits"] += int(cand.size)
    stats[f"{tag}_hash_false_positives"] += int((~exact).sum())
    return cand[exact], slot[exact], doc[exact]


class DecontamIndex:
    """Exact-substring decontamination against protected (sealed + dev) questions.

    Applied rule (``full_question``): a document is contaminated when it
    contains a protected question of at least ``min_short`` bytes as an exact
    substring. Candidates come from each question's rarest ``min_short``-byte
    window (fewest distinct protected questions containing it; first
    occurrence breaks ties): if question ``q`` occurs at document offset ``p``,
    its rarest window occurs at ``p + o``, so scanning every window of the
    document for those keys and comparing the aligned span
    ``doc[pos - o : pos - o + len(q)]`` byte for byte is complete and exact.

    Comparison rules, recorded but not applied:

    - ``strict_window``: the document contains any ``window``-byte window of a
      protected question, or a whole ``min_short..window-1``-byte question;
    - ``template``: the same, ignoring windows shared by at least
      ``template_min_questions`` distinct protected questions.

    Template phrases ("the greatest common factor of 10 and") trip both
    window rules on ordinary math prose, which is why they are not applied.
    """

    def __init__(self, questions: Sequence[bytes], window: int = 32, min_short: int = 24,
                 template_min_questions: int = 16, modules: Sequence[str] | None = None) -> None:
        if not 0 < min_short <= window:
            raise ValueError("need 0 < min_short <= window")
        if modules is not None and len(modules) != len(questions):
            raise ValueError("modules must align with questions")
        self.window = window
        self.min_short = min_short
        self.template_min_questions = template_min_questions
        self.n_questions = len(questions)
        protected = [i for i, q in enumerate(questions) if len(q) >= min_short]
        unprotected = [i for i, q in enumerate(questions) if len(q) < min_short]
        self.n_unprotected = len(unprotected)
        self.unprotected_by_module = dict(sorted(collections.Counter(
            modules[i] for i in unprotected).items())) if modules is not None else {}
        self.questions = [questions[i] for i in protected]
        self.n_long = sum(len(q) >= window for q in self.questions)
        self.n_short = len(self.questions) - self.n_long

        # Window table (comparison rules).
        long_q = [q for q in self.questions if len(q) >= window]
        data, starts = _concat(long_q)
        self.win, _ = _width_table(data, starts, window) if long_q else (
            _WidthTable(np.zeros(0, np.uint64), np.zeros((0, window), np.uint8), np.zeros(0, np.int64)), None)
        self.win_prefilter = _prefilter(self.win.keys, PREFILTER_BITS)

        # Rarest-window generator over every protected question.
        self.qdata, self.qstarts = _concat(self.questions)
        if self.questions:
            gen_all, (hashes, pos, qid, group) = _width_table(self.qdata, self.qstarts, min_short)
            rarity = gen_all.qcount[group]
            order = np.lexsort((pos, rarity, qid))
            first = np.ones(order.size, dtype=bool)
            first[1:] = qid[order][1:] != qid[order][:-1]
            pick = order[first]                      # one rarest window per question
            if not np.array_equal(qid[pick], np.arange(len(self.questions))):
                raise RuntimeError("every protected question needs a generator window")
            slot_all = group[pick]
            keys_idx, inverse = np.unique(slot_all, return_inverse=True)
            self.gen = _WidthTable(gen_all.keys[keys_idx], gen_all.reps[keys_idx], gen_all.qcount[keys_idx])
            by_key = np.argsort(inverse, kind="stable")
            self.gen_q = qid[pick][by_key]
            self.gen_off = (pos[pick] - self.qstarts[qid[pick]])[by_key]
            self.gen_ptr = np.zeros(keys_idx.size + 1, dtype=np.int64)
            np.cumsum(np.bincount(inverse, minlength=keys_idx.size), out=self.gen_ptr[1:])
        else:
            self.gen = _WidthTable(np.zeros(0, np.uint64), np.zeros((0, min_short), np.uint8),
                                   np.zeros(0, np.int64))
            self.gen_q = self.gen_off = np.zeros(0, np.int64)
            self.gen_ptr = np.zeros(1, np.int64)
        self.gen_prefilter = _prefilter(self.gen.keys, GEN_PREFILTER_BITS)

    def scan(self, data: np.ndarray, starts: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
        """Per-document drop masks under each rule, and match details.

        ``data`` holds the documents back to back; ``starts`` has length
        ``n_docs + 1``. Matches never cross a document boundary.
        """
        n_docs = starts.size - 1
        masks = {name: np.zeros(n_docs, dtype=bool) for name in ("full_question", "strict_window", "template")}
        stats: collections.Counter = collections.Counter()
        found: collections.Counter = collections.Counter()
        if data.size == 0 or not self.questions:
            return masks, {"stats": stats, "questions": found}
        sums = prefix_sums(data)

        if self.win.keys.size and data.size >= self.window:
            hashes = window_hashes(data, self.window, sums)
            _, slot, doc = _lookup(self.win, self.win_prefilter, hashes, data, starts, self.window,
                                   stats, "window")
            masks["strict_window"][doc] = True
            if self.template_min_questions <= 0:
                keep = np.ones(doc.size, dtype=bool)
            else:
                keep = self.win.qcount[slot] < self.template_min_questions
            masks["template"][doc[keep]] = True
            del hashes

        if data.size >= self.min_short:
            hashes = window_hashes(data, self.min_short, sums)
            pos, slot, doc = _lookup(self.gen, self.gen_prefilter, hashes, data, starts, self.min_short,
                                     stats, "generator")
            del hashes
            lo, hi = self.gen_ptr[slot], self.gen_ptr[slot + 1]
            reps = hi - lo
            entry = np.repeat(lo - np.cumsum(reps) + reps, reps) + np.arange(int(reps.sum()))
            pos, doc = np.repeat(pos, reps), np.repeat(doc, reps)
            q = self.gen_q[entry]
            begin = pos - self.gen_off[entry]
            qlen = self.qstarts[q + 1] - self.qstarts[q]
            fits = (begin >= starts[doc]) & (begin + qlen <= starts[doc + 1])
            stats["generator_alignments"] += int(fits.sum())
            view, qview = memoryview(data), memoryview(self.qdata)
            for b, n, qi, d in zip(begin[fits].tolist(), qlen[fits].tolist(), q[fits].tolist(),
                                   doc[fits].tolist()):
                qs = int(self.qstarts[qi])
                if view[b:b + n] == qview[qs:qs + n]:
                    masks["full_question"][d] = True
                    found[qi] += 1
                    if n < self.window:
                        masks["strict_window"][d] = True
                        masks["template"][d] = True
        stats["full_question_matches"] += sum(found.values())
        return masks, {"stats": stats, "questions": found}

    def question_text(self, qid: int) -> str:
        return self.qdata[self.qstarts[qid]:self.qstarts[qid + 1]].tobytes().decode("utf-8", errors="replace")

    def template_windows(self, top: int = 50) -> dict:
        """Windows the template comparison rule ignores: count and the most shared."""
        if self.template_min_questions <= 0:
            return {"count": 0, "top": []}
        idx = np.flatnonzero(self.win.qcount >= self.template_min_questions)
        idx = idx[np.argsort(-self.win.qcount[idx], kind="stable")]
        return {
            "count": int(idx.size),
            "top": [{"window": self.win.reps[i].tobytes().decode("utf-8", errors="replace"),
                     "questions": int(self.win.qcount[i])} for i in idx[:top]],
        }

    def describe(self) -> dict:
        return {
            "applied_rule": "full_question",
            "rules": {
                "full_question": (f"drop a web document that contains a protected (sealed or dev) question of "
                                  f">= {self.min_short} bytes as an exact byte substring"),
                "strict_window": (f"comparison only: any {self.window}-byte window of a protected question, or a "
                                  f"whole {self.min_short}..{self.window - 1}-byte protected question"),
                "template": (f"comparison only: strict_window ignoring windows shared by >= "
                             f"{self.template_min_questions} distinct protected questions"),
            },
            "method": {
                "hash": "polynomial sum_j b[j]*B**j mod 2**64 over uint64 prefix sums",
                "base": hex(HASH_BASE),
                "window_prefilter_bits": PREFILTER_BITS,
                "generator_prefilter_bits": GEN_PREFILTER_BITS,
                "generator": (f"each protected question's rarest {self.min_short}-byte window; every hit is "
                              "confirmed byte-exact, then the aligned whole question is compared byte-exact"),
            },
            "window_bytes": self.window,
            "min_question_bytes": self.min_short,
            "template_min_questions": self.template_min_questions,
            "protected_questions_total": self.n_questions,
            "protected_questions_matched_by_rule": len(self.questions),
            "questions_at_least_window_bytes": self.n_long,
            "questions_short_exact": self.n_short,
            "unprotected_short_questions": self.n_unprotected,
            "unprotected_short_questions_by_module": self.unprotected_by_module,
            "unique_windows": int(self.win.keys.size),
            "generator_keys": int(self.gen.keys.size),
            "template_windows": self.template_windows(),
        }


# --------------------------------------------------------------------------- #
# DeepMind mathematics episodes
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class DMResult:
    protected_questions: list[bytes]
    protected_modules: list[str]
    manifest: dict


def _module_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.txt"))


def _read_module(path: Path) -> list[tuple[str, str]]:
    pairs = module_pairs(path, sys.maxsize)
    for question, answer in pairs:
        question.encode("utf-8", errors="strict")
        answer.encode("utf-8", errors="strict")
    return pairs


def _digest128(question: str) -> tuple[int, int]:
    d = hashlib.sha256(question.encode("utf-8")).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:16], "little")


def build_dm(cfg: "BuildConfig", out_path: Path, log: Log) -> DMResult:
    train_dir, interp_dir = cfg.dm_root / "train-easy", cfg.dm_root / "interpolate"
    train_files = _module_files(train_dir)
    if cfg.expected_train_modules is not None and len(train_files) != cfg.expected_train_modules:
        raise RuntimeError(f"expected {cfg.expected_train_modules} train-easy modules, "
                           f"found {len(train_files)}")
    gradable = set(cfg.gradable_modules)
    missing = [m for m in cfg.gradable_modules if not (interp_dir / f"{m}.txt").exists()]
    if missing:
        raise RuntimeError(f"missing interpolate module files: {missing}")
    missing = [m for m in cfg.gradable_modules if not (train_dir / f"{m}.txt").exists()]
    if missing:
        raise RuntimeError(f"missing train-easy module files: {missing}")

    # Sealed: interpolate rows of the gradable modules, deduped (keep first).
    sealed_rows: list[tuple[str, str, str, str]] = []
    sealed_ids: set[str] = set()
    sealed_counts = {}
    for module in cfg.gradable_modules:
        pairs = _read_module(interp_dir / f"{module}.txt")
        kept = 0
        for question, answer in pairs:
            pid = problem_id(question)
            if pid in sealed_ids:
                continue
            sealed_ids.add(pid)
            sealed_rows.append((pid, module, question, answer))
            kept += 1
        sealed_counts[module] = {"available": len(pairs), "kept": kept}
    log(f"dm sealed: {len(sealed_rows)} rows from {len(cfg.gradable_modules)} modules")

    # Pass 1: 128-bit question digests of every train-easy row, global
    # keep-first dedupe across modules in sorted module order.
    hi_parts, lo_parts = [], []
    for path in train_files:
        pairs = _read_module(path)
        digests = np.array([_digest128(q) for q, _ in pairs], dtype=np.uint64).reshape(-1, 2)
        lo_parts.append(digests[:, 0])
        hi_parts.append(digests[:, 1])
    sizes = [p.size for p in lo_parts]
    lo, hi = np.concatenate(lo_parts), np.concatenate(hi_parts)
    del lo_parts, hi_parts
    gidx = np.arange(lo.size, dtype=np.int64)
    order = np.lexsort((gidx, lo, hi))
    first = np.ones(order.size, dtype=bool)
    first[1:] = (lo[order][1:] != lo[order][:-1]) | (hi[order][1:] != hi[order][:-1])
    keep_first = np.zeros(lo.size, dtype=bool)
    keep_first[order[first]] = True
    del lo, hi, gidx, order, first
    log(f"dm train-easy: {keep_first.size} rows read, {int((~keep_first).sum())} duplicates")

    # Pass 2: cap per module (seeded), split dev/train, drop sealed overlap.
    schema = pa.schema([("problem_id", pa.string()), ("module", pa.string()), ("split", pa.string()),
                        ("question", pa.string()), ("answer", pa.string()), ("gradable", pa.bool_())])
    per_module: dict[str, dict] = {}
    lengths = {s: {"q": [], "a": []} for s in SPLITS}
    alphabet: set[str] = set()
    majority: dict[str, str] = {}
    protected: list[bytes] = []
    protected_modules: list[str] = []
    split_ids = {"train": set(), "dev": set()}
    removed_sealed_total = 0
    all_ascii = True
    with pq.ParquetWriter(out_path, schema) as writer:
        offset = 0
        for path, size in zip(train_files, sizes):
            module = path.stem
            pairs = _read_module(path)
            if len(pairs) != size:
                raise RuntimeError(f"{path} changed between passes")
            unique_idx = np.flatnonzero(keep_first[offset:offset + size])
            offset += size
            if unique_idx.size > cfg.dm_cap:
                chosen = np.sort(rng_for(cfg.seed, f"dm-cap:{module}").choice(
                    unique_idx, size=cfg.dm_cap, replace=False))
            else:
                chosen = unique_idx
            cols = {k: [] for k in schema.names}
            counts = collections.Counter()
            answers = collections.Counter()
            for i in chosen:
                question, answer = pairs[i]
                pid = problem_id(question)
                if pid in sealed_ids:
                    counts["removed_sealed_overlap"] += 1
                    continue
                split = "dev" if is_dev(pid, cfg.dev_modulus) else "train"
                counts[split] += 1
                split_ids[split].add(pid)
                cols["problem_id"].append(pid)
                cols["module"].append(module)
                cols["split"].append(split)
                cols["question"].append(question)
                cols["answer"].append(answer)
                cols["gradable"].append(module in gradable)
                qb, ab = question.encode("utf-8"), answer.encode("utf-8")
                all_ascii &= question.isascii() and answer.isascii()
                lengths[split]["q"].append(len(qb))
                lengths[split]["a"].append(len(ab))
                if split == "dev":
                    protected.append(qb)
                    protected_modules.append(module)
                if module in gradable:
                    alphabet.update(answer)
                    if split == "train":
                        answers[answer] += 1
            if module in gradable and answers:
                majority[module] = answers.most_common(1)[0][0]
            writer.write_table(pa.Table.from_pydict(cols, schema=schema))
            removed_sealed_total += counts["removed_sealed_overlap"]
            per_module[module] = {
                "gradable": module in gradable,
                "available": size,
                "unique": int(unique_idx.size),
                "capped": int(chosen.size),
                "train": counts["train"],
                "dev": counts["dev"],
                "removed_sealed_overlap": counts["removed_sealed_overlap"],
            }
            log(f"dm {module}: {per_module[module]}")

        cols = {k: [] for k in schema.names}
        for pid, module, question, answer in sealed_rows:
            cols["problem_id"].append(pid)
            cols["module"].append(module)
            cols["split"].append("sealed")
            cols["question"].append(question)
            cols["answer"].append(answer)
            cols["gradable"].append(True)
            qb, ab = question.encode("utf-8"), answer.encode("utf-8")
            all_ascii &= question.isascii() and answer.isascii()
            lengths["sealed"]["q"].append(len(qb))
            lengths["sealed"]["a"].append(len(ab))
            protected.append(qb)
            protected_modules.append(module)
            alphabet.update(answer)
        writer.write_table(pa.Table.from_pydict(cols, schema=schema))

    if split_ids["train"] & split_ids["dev"] or (split_ids["train"] | split_ids["dev"]) & sealed_ids:
        raise RuntimeError("DM splits are not disjoint by problem_id")

    for module, counts in sealed_counts.items():
        per_module.setdefault(module, {})["sealed"] = counts["kept"]
        per_module[module]["sealed_available"] = counts["available"]

    baseline = {}
    sealed_by_module = collections.defaultdict(list)
    for _, module, _, answer in sealed_rows:
        sealed_by_module[module].append(answer)
    for module, answers in sealed_by_module.items():
        top = majority.get(module)
        baseline[module] = {
            "majority_answer": top,
            "accuracy": float(np.mean([a == top for a in answers])) if top is not None else 0.0,
            "sealed_rows": len(answers),
        }

    length_stats = {}
    for split in SPLITS:
        q = np.asarray(lengths[split]["q"], dtype=np.int64)
        a = np.asarray(lengths[split]["a"], dtype=np.int64)
        length_stats[split] = {
            "rows": int(q.size),
            "question_bytes": percentiles(q),
            "answer_bytes": percentiles(a),
            "episode_tokens": percentiles(q + a + EPISODE_OVERHEAD),
        }

    manifest = {
        "rows": {s: length_stats[s]["rows"] for s in SPLITS},
        "per_module": per_module,
        "gradable_modules": list(cfg.gradable_modules),
        "rules": {
            "reader": "scripts.build_deepmind_eval_set.module_pairs (question line, answer line; both stripped)",
            "problem_id": "sha256 hex of the stripped question's UTF-8 bytes",
            "train_easy_dedupe": "global keep-first by problem_id over sorted module files "
                                 "(128-bit digest prefix used for the dedupe pass)",
            "cap": f"seeded random selection of at most {cfg.dm_cap} unique rows per module, kept in file order",
            "dev": f"int(problem_id[:8], 16) % {cfg.dev_modulus} == 0",
            "sealed": "all interpolate rows of the gradable modules, keep-first by problem_id",
            "sealed_overlap": "train/dev rows whose problem_id is sealed are removed",
        },
        "train_easy_duplicates_removed": int((~keep_first).sum()),
        "sealed_overlap_removed": removed_sealed_total,
        "all_ascii": bool(all_ascii),
        "length_stats": length_stats,
        "episode_tokens_formula": "len(q) + len(a) + 5 + K (EOT, THINK, END_THINK, ANSWER, END_ANSWER, K slots); "
                                  "recorded at K = 0, matching text.episode_ids(q, a, 0)",
        "answer_alphabet": "".join(sorted(alphabet)),
        "majority_baseline_sealed": baseline,
        "majority_baseline_sealed_mean": float(np.mean([b["accuracy"] for b in baseline.values()]))
        if baseline else 0.0,
    }
    return DMResult(protected_questions=protected, protected_modules=protected_modules, manifest=manifest)


# --------------------------------------------------------------------------- #
# Web documents
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class WebSource:
    name: str
    files: list[Path]
    weight: float


@functools.lru_cache(maxsize=None)
def _parquet(path: Path) -> pq.ParquetFile:
    return pq.ParquetFile(path)


def _row_groups(files: Sequence[Path]) -> Iterator[tuple[int, int, int]]:
    for fi, path in enumerate(files):
        meta = _parquet(path).metadata
        for rg in range(meta.num_row_groups):
            yield fi, rg, meta.row_group(rg).num_rows


def _read_text(files: Sequence[Path], fi: int, rg: int) -> pa.Array:
    column = _parquet(files[fi]).read_row_group(rg, columns=["text"]).column("text")
    return column.combine_chunks()


def _binary_parts(texts: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """(data bytes, offsets) of a string array; validates strict UTF-8."""
    texts.validate(full=True)
    binary = texts.cast(pa.large_binary())
    offsets = np.frombuffer(binary.buffers()[1], dtype=np.int64)[binary.offset:binary.offset + len(binary) + 1]
    data = np.frombuffer(binary.buffers()[2], dtype=np.uint8) if binary.buffers()[2] is not None \
        else np.zeros(0, np.uint8)
    return data[offsets[0]:offsets[-1]], offsets - offsets[0]


def encode_documents(texts: Sequence[str]) -> np.ndarray:
    """Reference encoding: ``[EOT] + utf8(text)`` per document, concatenated."""
    parts = []
    for text in texts:
        parts.append(np.array([vocab.EOT], dtype=np.uint16))
        parts.append(np.frombuffer(text.encode("utf-8", errors="strict"), dtype=np.uint8).astype(np.uint16))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)


def decode_documents(stream: np.ndarray) -> list[str]:
    """Inverse of ``encode_documents`` (strict UTF-8)."""
    stream = np.asarray(stream)
    if stream.size and stream[0] != vocab.EOT:
        raise ValueError("stream must start with EOT")
    bounds = np.flatnonzero(stream == vocab.EOT).tolist() + [stream.size]
    return [stream[a + 1:b].astype(np.uint8).tobytes().decode("utf-8", errors="strict")
            for a, b in zip(bounds[:-1], bounds[1:])]


@dataclasses.dataclass
class _SourceIndex:
    src: WebSource
    groups: list[tuple[int, int, int]]   # (file index, row group, rows)
    rg_start: np.ndarray                 # first global row of each row group (+ total)
    lengths: np.ndarray                  # UTF-8 bytes; EMPTY / DUPLICATE markers
    digests: np.ndarray                  # (n, 2) uint64 blake2b-128 of the UTF-8 bytes
    manifest: dict


EMPTY, DUPLICATE = -1, -2


def _doc_digests(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    view = memoryview(data)
    joined = b"".join(hashlib.blake2b(view[a:b], digest_size=16).digest()
                      for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist()))
    return np.frombuffer(joined, dtype=np.uint64).reshape(-1, 2)


def _index_source(src: WebSource, log: Log) -> _SourceIndex:
    """Pass A: strict-UTF-8 validation, byte length and content digest of every document."""
    groups = list(_row_groups(src.files))
    rg_start = np.zeros(len(groups) + 1, dtype=np.int64)
    np.cumsum([g[2] for g in groups], out=rg_start[1:])
    lengths = np.empty(rg_start[-1], dtype=np.int64)
    digests = np.zeros((rg_start[-1], 2), dtype=np.uint64)
    for k, (fi, rg, _) in enumerate(groups):
        texts = _read_text(src.files, fi, rg)
        data, offsets = _binary_parts(texts)
        trimmed = pc.binary_length(pc.utf8_trim_whitespace(texts)).fill_null(0).to_numpy(zero_copy_only=False)
        sl = slice(rg_start[k], rg_start[k + 1])
        lengths[sl] = np.where(trimmed > 0, np.diff(offsets), EMPTY)
        digests[sl] = _doc_digests(data, offsets)
        if k % 500 == 0:
            log(f"web {src.name}: indexed {k}/{len(groups)} row groups")
    empty = int((lengths == EMPTY).sum())
    log(f"web {src.name}: {lengths.size} docs, {empty} empty, {int(lengths[lengths > 0].sum())} bytes")
    return _SourceIndex(src, groups, rg_start, lengths, digests,
                        {"documents_total": int(lengths.size), "documents_empty": empty})


def _dedupe_sources(indices: Sequence[_SourceIndex]) -> dict:
    """Global exact-content dedupe: keep the first occurrence in source order, then row order."""
    sizes = [ix.lengths.size for ix in indices]
    source = np.repeat(np.arange(len(indices)), sizes)
    valid = np.concatenate([ix.lengths > 0 for ix in indices])
    lo = np.concatenate([ix.digests[:, 0] for ix in indices])
    hi = np.concatenate([ix.digests[:, 1] for ix in indices])
    sel = np.flatnonzero(valid)
    order = sel[np.lexsort((sel, lo[sel], hi[sel]))]
    first = np.ones(order.size, dtype=bool)
    first[1:] = (lo[order][1:] != lo[order][:-1]) | (hi[order][1:] != hi[order][:-1])
    keeper = order[first][np.cumsum(first) - 1]
    dup, kept_by = order[~first], keeper[~first]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    summary = {}
    for i, ix in enumerate(indices):
        mine = source[dup] == i
        ix.lengths[dup[mine] - offsets[i]] = DUPLICATE
        by = collections.Counter(indices[s].src.name for s in source[kept_by[mine]].tolist())
        ix.manifest["duplicates_removed"] = int(mine.sum())
        ix.manifest["duplicates_of"] = dict(by)
        summary[ix.src.name] = {"removed": int(mine.sum()), "duplicate_of": dict(by)}
    return {"rule": "exact UTF-8 byte identity (blake2b-128) across all sources; keep the first occurrence in "
                    "source order " + ", ".join(ix.src.name for ix in indices) + ", then parquet row order",
            "documents_removed": int(dup.size), "by_source": summary}


@dataclasses.dataclass
class _SourceSelection:
    name: str
    scratch: Path
    val: list[tuple[int, int]]      # (scratch offset, length) in rank order
    train: list[tuple[int, int]]
    manifest: dict
    questions: collections.Counter  # protected question id -> matches in the candidate pool


def _select_source(ix: _SourceIndex, train_budget: int, val_budget: int, cfg: "BuildConfig",
                   index: DecontamIndex, scratch_dir: Path, log: Log) -> _SourceSelection:
    src, lengths = ix.src, ix.lengths
    # Seeded document order; candidate prefix covers both budgets plus margin.
    perm = rng_for(cfg.seed, f"web-order:{src.name}").permutation(lengths.size)
    perm = perm[lengths[perm] > 0]
    need = (train_budget + val_budget) * (1.0 + cfg.candidate_margin)
    cum = np.cumsum(lengths[perm])
    n_cand = int(min(perm.size, np.searchsorted(cum, need, side="left") + 1))
    cand_rows = perm[:n_cand]
    log(f"web {src.name}: {n_cand} candidate docs ({int(cum[n_cand - 1])} bytes)")

    # Pass B: copy candidates to scratch in file order and scan them.
    scratch = scratch_dir / f"{src.name}.bin"
    cand_off = np.full(n_cand, -1, dtype=np.int64)
    cand_len = np.zeros(n_cand, dtype=np.int64)
    masks = {name: np.zeros(n_cand, dtype=bool) for name in ("full_question", "strict_window", "template")}
    scan_stats: collections.Counter = collections.Counter()
    questions: collections.Counter = collections.Counter()
    rank_order = np.argsort(cand_rows, kind="stable")
    sorted_rows = cand_rows[rank_order]
    rg_of = np.searchsorted(ix.rg_start, sorted_rows, side="right") - 1
    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pending_bytes = 0
    written = 0

    def flush(handle) -> None:
        nonlocal pending, pending_bytes, written
        if not pending:
            return
        ranks = np.concatenate([p[0] for p in pending])
        lens = np.concatenate([p[1] for p in pending])
        data = np.concatenate([p[2] for p in pending])
        starts = np.zeros(lens.size + 1, dtype=np.int64)
        np.cumsum(lens, out=starts[1:])
        found, details = index.scan(data, starts)
        scan_stats.update(details["stats"])
        questions.update(details["questions"])
        for name, mask in found.items():
            masks[name][ranks] = mask
        cand_off[ranks] = written + starts[:-1]
        cand_len[ranks] = lens
        handle.write(data.tobytes())
        written += data.size
        pending, pending_bytes = [], 0

    with scratch.open("wb") as handle:
        boundaries = np.flatnonzero(np.diff(rg_of)) + 1
        for lo, hi in zip(np.concatenate([[0], boundaries]), np.concatenate([boundaries, [sorted_rows.size]])):
            k = int(rg_of[lo])
            fi, rg, _ = ix.groups[k]
            rows = sorted_rows[lo:hi]
            texts = _read_text(src.files, fi, rg).take(pa.array(rows - ix.rg_start[k]))
            data, offsets = _binary_parts(texts)
            if not np.array_equal(_doc_digests(data, offsets), ix.digests[rows]):
                raise RuntimeError(f"{src.name}: document bytes changed between passes")
            pending.append((rank_order[lo:hi], np.diff(offsets), data.copy()))
            pending_bytes += data.size
            if pending_bytes >= cfg.scan_batch_bytes:
                flush(handle)
        flush(handle)
    if (cand_off < 0).any() or not np.array_equal(cand_len, lengths[cand_rows]):
        raise RuntimeError(f"{src.name}: candidate bytes do not match pass-A lengths")
    log(f"web {src.name}: scanned {written} bytes, {dict(scan_stats)}")

    val, train = [], []
    val_bytes = train_bytes = 0
    considered = 0
    counts = {"val": collections.Counter(), "train": collections.Counter()}
    for rank in range(n_cand):
        if train_bytes >= train_budget:
            break
        split = "val" if val_bytes < val_budget else "train"
        considered += 1
        for name in ("full_question", "strict_window", "template"):
            counts[split][name] += int(masks[name][rank])
        if masks["full_question"][rank]:
            continue
        item = (int(cand_off[rank]), int(cand_len[rank]))
        if split == "val":
            val.append(item)
            val_bytes += item[1]
        else:
            train.append(item)
            train_bytes += item[1]
    if val_bytes < val_budget or train_bytes < train_budget:
        raise RuntimeError(f"{src.name}: candidate pool exhausted (val {val_bytes}/{val_budget}, "
                           f"train {train_bytes}/{train_budget}); raise --candidate-margin")

    def rule_counts(c: collections.Counter) -> dict:
        return {"dropped_full_question": c["full_question"],
                "strict_window_comparison": c["strict_window"],
                "template_comparison": c["template"]}

    manifest = dict(ix.manifest)
    manifest.update({
        "weight": src.weight,
        "documents_eligible": int((lengths > 0).sum()),
        "candidate_documents": n_cand,
        "documents_considered": considered,
        "val": {"documents": len(val), "bytes": val_bytes, "tokens": val_bytes + len(val),
                "budget_bytes": val_budget},
        "train": {"documents": len(train), "bytes": train_bytes, "tokens": train_bytes + len(train),
                  "budget_bytes": train_budget},
        "decontam": {
            "val": rule_counts(counts["val"]),
            "train": rule_counts(counts["train"]),
            "candidate_pool": {name: int(m.sum()) for name, m in masks.items()},
            "candidate_pool_distinct_questions_found": len(questions),
            "scan": dict(scan_stats),
        },
    })
    log(f"web {src.name}: val {len(val)} docs/{val_bytes} B, train {len(train)} docs/{train_bytes} B, "
        f"decontam {manifest['decontam']['val']} {manifest['decontam']['train']}")
    return _SourceSelection(src.name, scratch, val, train, manifest, questions)


def _write_stream(path: Path, selections: Sequence[_SourceSelection], split: str, seed: int,
                  log: Log) -> dict:
    docs = [getattr(s, split) for s in selections]
    labels = np.repeat(np.arange(len(selections)), [len(d) for d in docs])
    rng_for(seed, f"web-interleave:{split}").shuffle(labels)
    total = sum(n + 1 for d in docs for _, n in d)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(total,))
    maps = [np.memmap(s.scratch, dtype=np.uint8, mode="r") if s.scratch.stat().st_size else
            np.zeros(0, np.uint8) for s in selections]
    cursor = [0] * len(selections)
    pos = 0
    for i, label in enumerate(labels):
        off, n = docs[label][cursor[label]]
        cursor[label] += 1
        out[pos] = vocab.EOT
        out[pos + 1:pos + 1 + n] = maps[label][off:off + n]
        pos += n + 1
        if i % 100_000 == 0 and i:
            log(f"{path.name}: {i}/{labels.size} docs")
    if pos != total:
        raise RuntimeError("stream length mismatch")
    out.flush()
    del out, maps
    return {"documents": int(labels.size), "tokens": int(total),
            "documents_by_source": {s.name: len(d) for s, d in zip(selections, docs)}}


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class BuildConfig:
    out: Path
    sources: list[WebSource]
    dm_root: Path
    seed: int = 0
    train_bytes: int = 1_500_000_000
    val_bytes_per_source: int = 2_000_000
    dm_cap: int = 120_000
    dev_modulus: int = 64
    window: int = 32
    min_short: int = 24
    template_min_questions: int = 16
    candidate_margin: float = 0.05
    # Scan batches stay small so the uint64 temporaries (8x the batch) fit
    # under glibc's mmap threshold and are reused instead of freshly
    # page-faulted per batch: 2 MB batches scan ~18x faster than 32 MB here.
    scan_batch_bytes: int = 2 << 20
    gradable_modules: tuple[str, ...] = tuple(DEEPMIND_EASY_MODULES)
    expected_train_modules: int | None = 56


def _input_record(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "sha256": sha256_file(path),
            "_mtime_ns": stat.st_mtime_ns}


def build(cfg: BuildConfig) -> dict:
    log = Log()
    out = Path(cfg.out)
    partial = out.with_name(out.name + ".partial")
    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    if partial.exists():
        raise FileExistsError(f"stale partial build directory exists: {partial}; remove it first")
    weights = sum(s.weight for s in cfg.sources)
    if not np.isclose(weights, 1.0):
        raise ValueError(f"source weights sum to {weights}, not 1")
    for src in cfg.sources:
        if not src.files:
            raise FileNotFoundError(f"no input files for source {src.name}")
    partial.mkdir(parents=True)
    scratch_dir = partial / "_scratch"
    scratch_dir.mkdir()

    log("hashing inputs")
    inputs = {src.name: [_input_record(p) for p in src.files] for src in cfg.sources}
    dm_files = sorted((cfg.dm_root / "train-easy").glob("*.txt")) + \
        [cfg.dm_root / "interpolate" / f"{m}.txt" for m in cfg.gradable_modules]
    inputs["deepmind_mathematics"] = [_input_record(p) for p in dm_files]

    dm = build_dm(cfg, partial / "dm.parquet", log)
    index = DecontamIndex(dm.protected_questions, cfg.window, cfg.min_short, cfg.template_min_questions,
                          modules=dm.protected_modules)
    log(f"decontam index: {index.win.keys.size} windows, {index.gen.keys.size} generator keys, "
        f"{index.n_unprotected} unprotected short questions")
    del dm.protected_questions, dm.protected_modules

    source_indices = [_index_source(src, log) for src in cfg.sources]
    dedupe = _dedupe_sources(source_indices)
    log(f"web dedupe: {dedupe}")
    selections = []
    for ix in source_indices:
        budget = int(round(cfg.train_bytes * ix.src.weight))
        selections.append(_select_source(ix, budget, cfg.val_bytes_per_source, cfg, index, scratch_dir, log))
    del source_indices
    found: collections.Counter = collections.Counter()
    for sel in selections:
        found.update(sel.questions)
    streams = {
        "web_train": _write_stream(partial / "web_train.npy", selections, "train", cfg.seed, log),
        "web_val": _write_stream(partial / "web_val.npy", selections, "val", cfg.seed, log),
    }
    shutil.rmtree(scratch_dir)

    for records in inputs.values():
        for rec in records:
            stat = Path(rec["path"]).stat()
            if stat.st_size != rec["bytes"] or stat.st_mtime_ns != rec.pop("_mtime_ns"):
                raise RuntimeError(f"input changed during build: {rec['path']}")

    outputs = {}
    for name in ("web_train.npy", "web_val.npy", "dm.parquet"):
        path = partial / name
        outputs[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    source_path = Path(__file__).resolve()
    manifest = {
        "schema": SCHEMA,
        "vocab": vocab.Bytes().contract(),
        "created_unix": int(time.time()),
        "builder": {"module": "postraining.latent_jepa.build_corpus", "source_sha256": sha256_file(source_path),
                    "git_head": _git_head(), "argv": sys.argv},
        "seeds": {"seed": cfg.seed, "derivation": "np.random.SeedSequence([seed, int(sha256(tag)[:16], 16)])",
                  "tags": ["web-order:<source>", "web-interleave:<split>", "dm-cap:<module>"]},
        "inputs": inputs,
        "web": {
            "document_encoding": "[EOT=256] + strict UTF-8 bytes of the parquet `text` column; uint16",
            "empty_rule": "null or utf8_trim_whitespace(text) == '' is dropped",
            "budget_rule": "bytes = UTF-8 text bytes (EOT excluded); after global content dedupe, per source, "
                           "documents taken whole in seeded shuffled order: val first until >= val budget, then "
                           "train until >= train budget; contaminated documents are skipped",
            "dedupe": dedupe,
            "train_bytes": cfg.train_bytes,
            "val_bytes_per_source": cfg.val_bytes_per_source,
            "weights": {s.name: s.weight for s in cfg.sources},
            "candidate_margin": cfg.candidate_margin,
            "sources": {s.name: s.manifest for s in selections},
            "streams": streams,
        },
        "decontamination": {
            **index.describe(),
            "candidate_pool_distinct_questions_found": len(found),
            "candidate_pool_top_questions_found": [
                {"question": index.question_text(q), "matches": n} for q, n in found.most_common(20)],
        },
        "dm": dm.manifest,
        "outputs": outputs,
    }
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(partial, out)
    log(f"done: {out}")
    return manifest


def default_sources(root: Path) -> dict[str, str]:
    base = root / "data" / "pretraining_sources"
    return {
        "finemath": str(base / "finemath_4plus" / "finemath-4plus" / "*.parquet"),
        "open_web_math": str(base / "open_web_math" / "data" / "*.parquet"),
        "fineweb_edu": str(base / "fineweb_edu_dedup" / "fineweb-edu-dedup" / "*.parquet"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    root = _repo_root()
    globs = default_sources(root)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--finemath", default=globs["finemath"], help="parquet glob")
    parser.add_argument("--open-web-math", default=globs["open_web_math"], help="parquet glob")
    parser.add_argument("--fineweb-edu", default=globs["fineweb_edu"], help="parquet glob")
    parser.add_argument("--weights", default="finemath=0.55,open_web_math=0.25,fineweb_edu=0.20")
    parser.add_argument("--dm-root", type=Path, default=root / "postraining/data/mathematics_dataset-v1.0")
    parser.add_argument("--train-bytes", type=float, default=1.5e9)
    parser.add_argument("--val-bytes-per-source", type=float, default=2e6)
    parser.add_argument("--dm-cap", type=int, default=120_000)
    parser.add_argument("--dev-modulus", type=int, default=64)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--min-short", type=int, default=24)
    parser.add_argument("--template-min-questions", type=int, default=16,
                        help="ignore windows shared by >= N protected questions (0 = strict rule)")
    parser.add_argument("--candidate-margin", type=float, default=0.05)
    args = parser.parse_args(argv)

    weights = dict(item.split("=") for item in args.weights.split(","))
    paths = {"finemath": args.finemath, "open_web_math": args.open_web_math, "fineweb_edu": args.fineweb_edu}
    if set(weights) != set(paths):
        parser.error(f"--weights must name exactly {sorted(paths)}")
    sources = [WebSource(name, [Path(p).resolve() for p in sorted(glob.glob(paths[name]))], float(weights[name]))
               for name in paths]
    cfg = BuildConfig(
        out=args.out.resolve(), sources=sources, dm_root=args.dm_root.resolve(), seed=args.seed,
        train_bytes=int(args.train_bytes), val_bytes_per_source=int(args.val_bytes_per_source),
        dm_cap=args.dm_cap, dev_modulus=args.dev_modulus, window=args.window, min_short=args.min_short,
        template_min_questions=args.template_min_questions, candidate_margin=args.candidate_margin,
    )
    build(cfg)


if __name__ == "__main__":
    main()
