#!/usr/bin/env python3
"""Write a new byte corpus and GPT-2 view without documents of encoded binary.

Uuencoded and base64 text is close to random to a language model and teaches it
nothing. The training stream is one fixed pass, so these documents do not average
out: they sit where the source put them, and 273 uuencoded ones made up 9% of the
atoms of steps 317 to 333 and spiked every run's training loss there. Everything
else keeps its order, so a run sees the same atoms until the first removal.

The byte corpus decides which documents go, as it decides selection for the view.
A document is removed from both, and a sample is re-tokenized to prove that the
two views' spans hold the same text. Sources are read only; validation shards
are hard links, because they are unchanged.

    .venv/bin/python scripts/filter_encoded_documents.py \
      --bytes data/datasets/bd_mathglm_v6_bytes_2k --gpt2 data/datasets/bd_mathglm_v6_gpt2_2k_v4 \
      --output-bytes data/datasets/bd_mathglm_v7_bytes_2k --output-gpt2 data/datasets/bd_mathglm_v7_gpt2_2k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import torch

from pretraining.engine.data import BYTE_EOT, GPT2_BYTE_LUT, GPT2_EOT, shard_tokens
from scripts.build_k3_pretrain_dataset import StreamingTokenShardWriter

SCHEMA = "encoded_document_filter/v1"
UUENCODED_LINE = re.compile(rb"^M[!-`]{60}\r?$", re.M)
BASE64_RUN = re.compile(rb"[A-Za-z0-9+/=]{64,}")
UPPER, LOWER = re.compile(rb"[A-Z]"), re.compile(rb"[a-z]")
UUENCODED_FRACTION = 0.5
# Partly encoded documents stay. A git-lfs pointer is 50% hash, and a notebook
# with an embedded image still has its text; the blobs themselves reach 98%.
BASE64_FRACTION = 0.75
RETOKENIZE_SAMPLE = 2000
LITERAL_EOT_BYTES = len(b"<|endoftext|>")


def encoded_kind(body: bytes) -> str | None:
    """The encoding that makes up most of a document, or None for text."""
    if not body:
        return None
    if sum(len(m.group()) for m in UUENCODED_LINE.finditer(body)) >= UUENCODED_FRACTION * len(body):
        return "uuencode"
    # Both cases: a long run of digits or a lowercase identifier is not base64.
    runs = (m.group() for m in BASE64_RUN.finditer(body))
    if sum(len(r) for r in runs if UPPER.search(r) and LOWER.search(r)) >= BASE64_FRACTION * len(body):
        return "base64"
    return None


def stream_shards(paths: list[Path], overlap: int) -> Iterator[np.ndarray]:
    """Each shard's unique atoms: every shard after the first repeats ``overlap``."""
    for index, path in enumerate(paths):
        yield np.asarray(shard_tokens(path))[overlap if index else 0 :]


def documents(chunks: Iterable[np.ndarray], eot: int) -> Iterator[tuple[int, int]]:
    """``(start, end)`` atoms of each non-empty document that an end-of-text closes.
    ``end`` is the end-of-text's position."""
    offset = start = 0
    for chunk in chunks:
        for position in np.flatnonzero(chunk == eot).tolist():
            end = offset + position
            if end > start:
                yield start, end
            start = end + 1
        offset += chunk.size


def read_atoms(paths: list[Path], overlap: int, spans: list[tuple[int, int]]) -> list[np.ndarray]:
    """The atoms of sorted ``spans``, across shard boundaries."""
    found: list[np.ndarray] = []
    offset, remaining = 0, iter(spans)
    span = next(remaining, None)
    parts: list[np.ndarray] = []
    for chunk in stream_shards(paths, overlap):
        while span is not None and span[0] < offset + chunk.size:
            parts.append(chunk[max(span[0] - offset, 0) : span[1] - offset])
            if span[1] > offset + chunk.size:
                break
            found.append(np.concatenate(parts))
            parts = []
            span = next(remaining, None)
        offset += chunk.size
    if span is not None:
        raise ValueError(f"span {span} lies past the stream's end at {offset}")
    return found


def select(paths: list[Path], overlap: int) -> tuple[list[dict], int]:
    """(each encoded document's record, how many documents there are). Reads the
    stream once, whole documents in memory, so a document can cross a shard."""
    removed: list[dict] = []
    ordinal = -1
    offset = 0
    carry = np.empty(0, dtype=np.uint16)
    for chunk in stream_shards(paths, overlap):
        atoms = np.concatenate((carry, chunk))
        start = 0
        for position in np.flatnonzero(atoms == BYTE_EOT).tolist():
            if position > start:
                ordinal += 1
                kind = encoded_kind(atoms[start:position].astype(np.uint8).tobytes())
                if kind is not None:
                    removed.append({"ordinal": ordinal, "kind": kind, "start": offset + start, "end": offset + position})
            start = position + 1
        offset += start
        carry = atoms[start:]
    return removed, ordinal + 1


def filtered_chunks(paths: list[Path], overlap: int, spans: list[tuple[int, int]]) -> Iterator[np.ndarray]:
    """The stream without each span and the end-of-text that closes it."""
    offset = 0
    position = 0
    for chunk in stream_shards(paths, overlap):
        cursor = 0
        while position < len(spans) and spans[position][0] < offset + chunk.size:
            start, end = spans[position]
            if start - offset > cursor:
                yield chunk[cursor : start - offset]
            if end + 1 > offset + chunk.size:
                cursor = chunk.size
                break
            cursor = end + 1 - offset
            position += 1
        if cursor < chunk.size:
            yield chunk[cursor:]
        offset += chunk.size
    if position != len(spans):
        raise ValueError("a removed span lies past the stream's end")


def write_shards(chunks: Iterable[np.ndarray], directory: Path, unique_per_shard: int, overlap: int) -> list[dict]:
    """Shards of ``unique_per_shard`` atoms plus ``overlap`` repeated into the
    next, the layout the loader's windows rely on. The last holds what remains."""
    written: list[dict] = []
    tail = np.empty(0, dtype=np.uint16)
    writer = None

    def open_next() -> StreamingTokenShardWriter:
        current = StreamingTokenShardWriter(directory / f"fineweb_train_{len(written):06d}.bin")
        if tail.size:
            current.append(tail)
        return current

    writer = open_next()
    for chunk in chunks:
        while chunk.size:
            room = unique_per_shard + overlap - writer.tokens
            piece, chunk = chunk[:room], chunk[room:]
            writer.append(piece)
            if writer.tokens == unique_per_shard + overlap:
                tail = np.concatenate((tail, piece))[-overlap:] if overlap else tail
                writer.close()
                written.append({"index": len(written), "tokens": writer.tokens})
                writer = open_next()
    tokens = writer.tokens
    writer.close()
    if tokens > tail.size:
        written.append({"index": len(written), "tokens": tokens})
    else:
        (directory / f"fineweb_train_{len(written):06d}.bin").unlink()
    return written


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def link_unchanged(source: Path, output: Path) -> list[str]:
    names = []
    for path in sorted(source.iterdir()):
        if path.suffix == ".bin" and not path.name.startswith("fineweb_train_"):
            os.link(path, output / path.name)
            names.append(path.name)
    return names


def align_view(byte_lengths: list[int], token_spans: list[tuple[int, int]], token_lengths: list[int]) -> list[tuple[int, int]]:
    """Each byte document's span in the token view. Ordinals do not line up: a
    document that quotes ``<|endoftext|>`` tokenizes it to the real end-of-text
    token, and so is several documents in the view."""
    aligned = []
    index = 0
    for ordinal, length in enumerate(byte_lengths):
        if index >= len(token_spans):
            raise ValueError(f"the view ended before byte document {ordinal}")
        first, total = index, token_lengths[index]
        while total < length and index + 1 < len(token_spans):
            index += 1
            total += LITERAL_EOT_BYTES + token_lengths[index]
        if total != length:
            raise ValueError(f"byte document {ordinal} has {length} bytes; the view's span has {total}")
        aligned.append((token_spans[first][0], token_spans[index][1]))
        index += 1
    if index != len(token_spans):
        raise ValueError(f"the view has {len(token_spans) - index} documents past the byte corpus's end")
    return aligned


def verify_alignment(byte_paths, overlap, tokens, byte_spans, token_spans, removed, kept_sample) -> dict:
    """Removed documents and a sample of kept ones re-tokenize to the view's atoms."""
    from scripts.build_math_mix_dataset import GPT2BatchEncoder

    wanted = sorted({r["ordinal"] for r in removed} | set(kept_sample))
    atoms = read_atoms(byte_paths, overlap, [byte_spans[o] for o in wanted])
    encoded = GPT2BatchEncoder().encode([a.astype(np.uint8).tobytes().decode("utf-8") for a in atoms])
    mismatched = [o for o, ids in zip(wanted, encoded) if list(ids) != tokens[token_spans[o][0] : token_spans[o][1]].tolist()]
    if mismatched:
        raise ValueError(f"the views' spans do not hold the same text: documents {mismatched[:10]}")
    return {"documents_checked": len(wanted), "removed_checked": len(removed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bytes", type=Path, required=True)
    parser.add_argument("--gpt2", type=Path, required=True)
    parser.add_argument("--output-bytes", type=Path, required=True)
    parser.add_argument("--output-gpt2", type=Path, required=True)
    args = parser.parse_args()

    byte_manifest = json.loads((args.bytes / "mix_manifest.json").read_text())
    view_manifest = json.loads((args.gpt2 / "mix_manifest.json").read_text())
    byte_paths = sorted(args.bytes.glob("fineweb_train_*.bin"))
    token_paths = sorted(args.gpt2.glob("fineweb_train_*.bin"))
    if len(token_paths) != 1:
        raise ValueError("the GPT-2 view is one training shard")
    overlap = byte_manifest["boundary_overlap_tokens"] // (len(byte_paths) - 1)

    removed, document_count = select(byte_paths, overlap)
    declared = int(view_manifest["splits"]["train"]["documents"])
    if document_count != declared:
        raise ValueError(f"byte corpus has {document_count} documents, the view declares {declared}")
    tokens = np.asarray(shard_tokens(token_paths[0]))
    lut = torch.load(GPT2_BYTE_LUT).numpy().astype(np.int64)
    cumulative = np.concatenate(([0], np.cumsum(lut[tokens])))
    view_documents = list(documents([tokens], GPT2_EOT))
    byte_spans = list(documents(stream_shards(byte_paths, overlap), BYTE_EOT))
    token_spans = align_view(
        [end - start for start, end in byte_spans],
        view_documents,
        [int(cumulative[end] - cumulative[start]) for start, end in view_documents],
    )
    del cumulative
    gone = {r["ordinal"] for r in removed}
    rng = np.random.default_rng(0)
    # Include the documents the view split, whose alignment rests on the literal.
    unsplit = set(view_documents)
    split = [o for o, span in enumerate(token_spans) if span not in unsplit]
    kept_sample = [o for o in rng.choice(document_count, RETOKENIZE_SAMPLE, replace=False).tolist() if o not in gone] + split
    alignment = {**verify_alignment(byte_paths, overlap, tokens, byte_spans, token_spans, removed, kept_sample), "split_by_literal_eot": len(split)}

    args.output_bytes.mkdir()
    args.output_gpt2.mkdir()
    spans = [(r["start"], r["end"]) for r in removed]
    unique_per_shard = byte_manifest["shards"][0]["tokens"] - overlap
    shards = write_shards(filtered_chunks(byte_paths, overlap, spans), args.output_bytes, unique_per_shard, overlap)
    token_removed = [token_spans[r["ordinal"]] for r in removed]
    view_shards = write_shards(
        filtered_chunks(token_paths, 0, token_removed), args.output_gpt2, np.iinfo(np.int32).max, 0
    )
    links = {"bytes": link_unchanged(args.bytes, args.output_bytes), "gpt2": link_unchanged(args.gpt2, args.output_gpt2)}

    (args.output_bytes / "source_manifest.json").write_bytes((args.bytes / "source_manifest.json").read_bytes())
    removed_atoms = sum(r["end"] - r["start"] + 1 for r in removed)
    kinds = {kind: sum(r["kind"] == kind for r in removed) for kind in {r["kind"] for r in removed}}
    record = {
        "schema": SCHEMA,
        "builder": "scripts/filter_encoded_documents.py",
        "builder_sha256": file_digest(Path(__file__)),
        "rules": {"uuencoded_fraction": UUENCODED_FRACTION, "base64_fraction": BASE64_FRACTION},
        "removed_documents": len(removed),
        "removed_by_kind": kinds,
        "removed_ordinals_sha256": hashlib.sha256(json.dumps(sorted(gone)).encode()).hexdigest(),
        "source_documents": document_count,
        "alignment": alignment,
        "unchanged_links": links,
    }
    unique = sum(s["tokens"] for s in shards) - overlap * (len(shards) - 1)
    (args.output_bytes / "removed_documents.json").write_text(json.dumps(removed, indent=0))
    (args.output_bytes / "mix_manifest.json").write_text(json.dumps({
        **byte_manifest,
        "version": "7",
        "encoded_document_filter": {
            **record,
            "removed_atoms": removed_atoms,
            "parent": str(args.bytes),
            "parent_manifest_sha256": file_digest(args.bytes / "mix_manifest.json"),
            "train_shards": [{**s, "sha256": file_digest(args.output_bytes / f"fineweb_train_{s['index']:06d}.bin")} for s in shards],
        },
        "shards": shards,
        "unique_stream_tokens": unique,
        "physical_shard_tokens": sum(s["tokens"] for s in shards),
        "boundary_overlap_tokens": overlap * (len(shards) - 1),
    }, indent=2))
    # The view's payload hash and source fingerprints describe its parent's bytes.
    stale = ("payload_sha256", "source_manifest_payload_sha256", "input_fingerprints", "source_manifest")
    view_train = view_manifest["splits"]["train"]
    (args.output_gpt2 / "mix_manifest.json").write_text(json.dumps({
        **{k: v for k, v in view_manifest.items() if k not in stale},
        "encoded_document_filter": {
            **record,
            "removed_atoms": sum(end - start + 1 for start, end in token_removed),
            "parent": str(args.gpt2),
            "parent_manifest_sha256": file_digest(args.gpt2 / "mix_manifest.json"),
            "byte_corpus": str(args.output_bytes),
            "byte_corpus_manifest_sha256": file_digest(args.output_bytes / "mix_manifest.json"),
            "train_sha256": file_digest(args.output_gpt2 / "fineweb_train_000000.bin"),
        },
        "splits": {
            **view_manifest["splits"],
            "train": {
                **view_train,
                "documents": document_count - len(removed),
                "target_tokens": sum(s["tokens"] for s in view_shards),
                "output_shard": str(args.output_gpt2 / "fineweb_train_000000.bin"),
                "input_shards": [str(args.output_bytes / f"fineweb_train_{s['index']:06d}.bin") for s in shards],
            },
        },
    }, indent=2))
    print(json.dumps({**record, "removed_atoms": removed_atoms, "byte_shards": len(shards), "view_tokens": view_shards[0]["tokens"]}, indent=1))


if __name__ == "__main__":
    main()
