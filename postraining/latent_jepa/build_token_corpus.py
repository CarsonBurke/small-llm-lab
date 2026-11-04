"""Re-encode a byte corpus (``build_corpus.py``) with a small BPE.

The token corpus holds exactly the parent's documents and DeepMind episodes
(same dedupe, decontamination, splits and order), so a byte run and a BPE run
differ only in the vocabulary. The BPE is byte-level, trained on a seeded
sample of the parent's training text (web documents and train-split DeepMind
questions and answers), with a pre-tokenizer that puts every digit in its own
piece: a number is one token per digit, and no token joins a digit to
anything. It defines no special tokens; the episode specials take the ids
after its own (``vocab.BPE``).

Outputs, in ``--out``:

- ``tokenizer.json``: the BPE.
- ``web_train.npy``/``web_val.npy``: uint16 ``[EOT] + ids(document)`` per
  parent document, in parent order.
- ``dm.parquet``: the parent's (hard-linked when the filesystem allows).
- ``dm_{question,answer}_{ids,offsets}.npy``: each episode's question and
  answer encoded separately, row-aligned with ``dm.parquet`` (ragged:
  ``ids[offsets[i]:offsets[i + 1]]``).

Every encoding is checked to decode back to the parent's exact bytes.

    python -m postraining.latent_jepa.build_token_corpus \\
        --parent data/datasets/latent_bytes_mathmix_v1 --out data/datasets/latent_tokens_mathmix_v1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from itertools import chain
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import tokenizers

from . import vocab
from .build_corpus import Log, _git_head, percentiles, rng_for, sha256_file

SCHEMA = "latent_jepa_token_corpus/v1"
PARENT_SCHEMA = "latent_jepa_byte_corpus/v1"
PRETOKENIZER = "Sequence([Digits(individual_digits=True), ByteLevel(add_prefix_space=False, use_regex=True)])"
ENCODE_CHUNK_BYTES = 32 << 20
SCAN_CHUNK = 1 << 26


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_tokenizer(texts: Iterator[str], text_ids: int, path: Path) -> vocab.BPE:
    """A byte-level BPE of at most ``text_ids`` entries (all 256 bytes
    included), saved to ``path``."""
    from tokenizers import pre_tokenizers, trainers

    tokenizer = make_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=text_ids, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[], show_progress=False)
    tokenizer.train_from_iterator(texts, trainer)
    tokenizer.save(str(path))
    bpe = vocab.BPE(path)
    if any(len(bpe.token_bytes(i)) == 0 for i in range(bpe.text_ids)):
        raise RuntimeError("the BPE has an empty token")
    if sorted(bpe.table[i][0] for i in range(bpe.text_ids) if len(bpe.table[i]) == 1) != list(range(256)):
        raise RuntimeError("the BPE does not cover all 256 bytes")
    digits = set(b"0123456789")
    if any(len(t) > 1 and digits & set(t) for t in bpe.table):
        raise RuntimeError("a BPE token joins a digit to another byte")
    return bpe


class ByteTable:
    """Vectorized id -> bytes for a BPE's text ids (the round-trip check)."""

    def __init__(self, bpe: vocab.BPE):
        self.lengths = np.array([len(t) for t in bpe.table], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])[:-1]
        self.flat = np.frombuffer(b"".join(bpe.table), dtype=np.uint8)

    def bytes_of(self, ids: np.ndarray) -> np.ndarray:
        ids = ids.astype(np.int64)
        lengths = self.lengths[ids]
        ends = np.cumsum(lengths)
        within = np.arange(ends[-1] if ends.size else 0) - np.repeat(ends - lengths, lengths)
        return self.flat[np.repeat(self.offsets[ids], lengths) + within]


def document_bounds(stream: np.ndarray) -> np.ndarray:
    """Start of every document (its EOT) in a byte stream, then its length."""
    if stream.size and stream[0] != vocab.EOT:
        raise ValueError("a byte stream must start with EOT")
    starts = [np.flatnonzero(stream[i : i + SCAN_CHUNK] == vocab.EOT) + i for i in range(0, stream.size, SCAN_CHUNK)]
    return np.concatenate([*starts, [stream.size]])


def _documents(stream: np.ndarray, bounds: np.ndarray, docs: Sequence[int]) -> list[str]:
    out = []
    for d in docs:
        body = np.asarray(stream[bounds[d] + 1 : bounds[d + 1]])
        if body.size and int(body.max()) >= vocab.BYTES:
            raise ValueError(f"document {d} holds a non-byte id")
        out.append(body.astype(np.uint8).tobytes().decode("utf-8", errors="strict"))
    return out


def encode_checked(bpe: vocab.BPE, table: ByteTable, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(ids, lengths): ``texts`` encoded and concatenated (uint16), after
    checking the ids decode to their exact bytes."""
    encoded = [e.ids for e in bpe.tokenizer.encode_batch_fast(texts, add_special_tokens=False)]
    lengths = np.fromiter(map(len, encoded), dtype=np.int64, count=len(encoded))
    flat = np.fromiter(chain.from_iterable(encoded), dtype=np.int64, count=int(lengths.sum()))
    if flat.size and int(flat.max()) >= bpe.text_ids:
        raise RuntimeError("the BPE emitted an id outside its text ids")
    raw = [t.encode("utf-8", errors="strict") for t in texts]
    want = np.frombuffer(b"".join(raw), dtype=np.uint8)
    got = table.bytes_of(flat)
    if got.size != want.size or not np.array_equal(got, want):
        raise RuntimeError("BPE encoding does not round-trip to the parent's bytes")
    # Per text too, so no id run straddles two texts.
    covered = np.concatenate([[0], np.cumsum(table.lengths[flat])])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    per_text = covered[offsets[1:]] - covered[offsets[:-1]]
    if not np.array_equal(per_text, np.fromiter(map(len, raw), dtype=np.int64, count=len(raw))):
        raise RuntimeError("BPE encoding does not round-trip text by text")
    return flat.astype(np.uint16), lengths


def with_eot(flat: np.ndarray, lengths: np.ndarray, eot: int) -> np.ndarray:
    """``[EOT] + ids`` per document, concatenated."""
    out = np.empty(flat.size + lengths.size, dtype=np.uint16)
    heads = np.concatenate([[0], np.cumsum(lengths)])[:-1] + np.arange(lengths.size)
    keep = np.ones(out.size, dtype=bool)
    keep[heads] = False
    out[heads], out[keep] = eot, flat
    return out


def encode_stream(bpe: vocab.BPE, table: ByteTable, stream: np.ndarray, log: Log, name: str) -> tuple[np.ndarray, dict]:
    """The parent byte stream's documents re-encoded, in order."""
    bounds = document_bounds(stream)
    count = len(bounds) - 1
    sizes = np.diff(bounds) - 1
    parts, tokens = [], np.zeros(count, dtype=np.int64)
    doc = 0
    while doc < count:
        end = doc + max(1, int(np.searchsorted(np.cumsum(sizes[doc:]), ENCODE_CHUNK_BYTES)))
        flat, tokens[doc:end] = encode_checked(bpe, table, _documents(stream, bounds, range(doc, end)))
        parts.append(with_eot(flat, tokens[doc:end], bpe.eot))
        doc = end
        if len(parts) % 10 == 0:
            log(f"{name}: {doc}/{count} documents")
    stats = {"documents": int(count), "bytes": int(sizes.sum()), "tokens": int(tokens.sum()),
             "tokens_per_byte": float(tokens.sum() / max(1, sizes.sum())), "document_tokens": percentiles(tokens)}
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16), stats


def encode_column(bpe: vocab.BPE, table: ByteTable, texts: list[str], chunk: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """(ids, offsets) of a text column, ragged and row-aligned."""
    flats, lengths = [], []
    for i in range(0, len(texts), chunk):
        flat, n = encode_checked(bpe, table, texts[i : i + chunk])
        flats.append(flat)
        lengths.append(n)
    lengths = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int64)
    return (np.concatenate(flats) if flats else np.zeros(0, dtype=np.uint16),
            np.concatenate([[0], np.cumsum(lengths)]))


def tokenizer_sample(stream: np.ndarray, frame: pd.DataFrame, web_bytes: int, dm_rows: int,
                     seed: int) -> tuple[list[str], dict]:
    """Seeded training text for the BPE: whole web documents in shuffled
    order up to ``web_bytes``, and ``dm_rows`` train-split episodes (question
    and answer as separate texts, as they are encoded)."""
    bounds = document_bounds(stream)
    sizes = np.diff(bounds) - 1
    order = rng_for(seed, "bpe-web").permutation(len(sizes))
    docs = np.sort(order[: int(np.searchsorted(np.cumsum(sizes[order]), web_bytes)) + 1])
    train = np.flatnonzero((frame["split"] == "train").to_numpy())
    rows = np.sort(rng_for(seed, "bpe-dm").choice(train, size=min(dm_rows, train.size), replace=False))
    questions, answers = frame["question"].to_numpy()[rows].tolist(), frame["answer"].to_numpy()[rows].tolist()
    texts = _documents(stream, bounds, docs) + questions + answers
    record = {"web_documents": int(docs.size), "web_bytes": int(sizes[docs].sum()), "dm_train_rows": int(rows.size),
              "dm_bytes": int(sum(len(t.encode("utf-8")) for t in questions + answers)),
              "rule": "web: whole web_train documents in rng_for(seed, 'bpe-web') shuffled order until >= web "
                      "bytes; dm: rng_for(seed, 'bpe-dm') rows of the train split without replacement; "
                      "question and answer are separate texts"}
    return texts, record


def build(parent: Path, out: Path, text_ids: int, web_sample_bytes: int, dm_sample_rows: int, seed: int,
          seq_len: int) -> dict:
    log = Log()
    if out.exists():
        raise SystemExit(f"{out} exists; corpora are immutable")
    parent_manifest_path = parent / "manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    if parent_manifest.get("schema") != PARENT_SCHEMA or parent_manifest.get("vocab") != vocab.Bytes().contract():
        raise SystemExit(f"{parent}: not a {PARENT_SCHEMA} corpus")
    for name, entry in parent_manifest["outputs"].items():
        if sha256_file(parent / name) != entry["sha256"]:
            raise SystemExit(f"{parent / name}: SHA-256 does not match the parent manifest")
    log("parent verified")
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        raise SystemExit(f"{partial} exists from an interrupted build; move it aside first")
    partial.mkdir(parents=True)

    web_train = np.load(parent / "web_train.npy", mmap_mode="r")
    frame = pd.read_parquet(parent / "dm.parquet", columns=["split", "question", "answer", "gradable"])
    texts, sample = tokenizer_sample(web_train, frame, web_sample_bytes, dm_sample_rows, seed)
    log(f"training the BPE on {len(texts)} texts")
    bpe = train_tokenizer(iter(texts), text_ids, partial / "tokenizer.json")
    del texts
    table = ByteTable(bpe)
    log(f"BPE: {bpe.text_ids} text ids, {bpe.size} total")

    web = {}
    for name in ("web_train", "web_val"):
        stream = np.load(parent / f"{name}.npy", mmap_mode="r")
        encoded, web[name] = encode_stream(bpe, table, stream, log, name)
        np.save(partial / f"{name}.npy", encoded)
        log(f"{name}: {web[name]['tokens']} tokens, {web[name]['tokens_per_byte']:.4f} tokens/byte")
        del encoded

    dm_lengths = {}
    for part in ("question", "answer"):
        ids, offsets = encode_column(bpe, table, frame[part].tolist())
        np.save(partial / f"dm_{part}_ids.npy", ids)
        np.save(partial / f"dm_{part}_offsets.npy", offsets)
        dm_lengths[part] = np.diff(offsets)
        log(f"dm {part}: {ids.size} tokens")
    try:
        os.link(parent / "dm.parquet", partial / "dm.parquet")
    except OSError:
        shutil.copy2(parent / "dm.parquet", partial / "dm.parquet")
    episode = dm_lengths["question"] + dm_lengths["answer"] + 5  # EOT, THINK, END_THINK, ANSWER, END_ANSWER
    byte_episode = sum(frame[c].str.encode("utf-8").str.len().to_numpy() for c in ("question", "answer")) + 5
    dm = {"encoding": "question and answer encoded separately, row-aligned with dm.parquet",
          "splits": {}}
    for split in ("train", "dev", "sealed"):
        rows = (frame["split"] == split).to_numpy()
        gradable = rows & frame["gradable"].to_numpy(bool)
        dm["splits"][split] = {
            "episode_tokens_at_0_slots": percentiles(episode[rows]),
            f"fit_{seq_len}": float((episode[rows] <= seq_len).mean()),
            f"gradable_fit_{seq_len}": float((episode[gradable] <= seq_len).mean()) if gradable.any() else None,
            "episode_tokens_per_byte": float(episode[rows].sum() / byte_episode[rows].sum()),
        }

    outputs = {}
    for path in sorted(partial.iterdir()):
        outputs[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest = {
        "schema": SCHEMA,
        "vocab": bpe.contract(),
        "created_unix": int(time.time()),
        "builder": {"module": "postraining.latent_jepa.build_token_corpus",
                    "source_sha256": sha256_file(Path(__file__).resolve()), "git_head": _git_head(), "argv": sys.argv},
        "parent": {"path": str(parent.resolve()), "manifest_sha256": sha256_file(parent_manifest_path),
                   "schema": PARENT_SCHEMA},
        "tokenizer": {"model": "byte-level BPE (HuggingFace tokenizers)", "tokenizers_version": tokenizers.__version__, "pre_tokenizer": PRETOKENIZER,
                      "requested_text_ids": text_ids, "text_ids": bpe.text_ids, "special_tokens": "none in the BPE; "
                      "the episode specials take ids text_ids.. (vocab.SPECIALS order)", "seed": seed,
                      "sample": sample},
        "web": {"document_encoding": "[EOT] + BPE ids of the parent document's text; uint16; parent order",
                **web},
        "dm": dm,
        "round_trip": "every web document, question and answer decodes to the parent's exact UTF-8 bytes",
        "outputs": outputs,
    }
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(partial, out)
    log(f"done: {out}")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", type=Path, required=True, help="the byte corpus to re-encode")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-ids", type=int, default=2048 - len(vocab.SPECIALS),
                        help="BPE size; the specials follow (default: 2048 ids in all)")
    parser.add_argument("--web-sample-bytes", type=float, default=96e6)
    parser.add_argument("--dm-sample-rows", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=128, help="the window the fit statistics are reported at")
    args = parser.parse_args(argv)
    build(args.parent.resolve(), args.out.resolve(), args.text_ids, int(args.web_sample_bytes), args.dm_sample_rows,
          args.seed, args.seq_len)


if __name__ == "__main__":
    main()
