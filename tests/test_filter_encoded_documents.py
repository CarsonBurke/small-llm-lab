"""The corpus filter's selection, stream surgery and shard layout, on small shards."""

from __future__ import annotations

import base64
import random
from pathlib import Path

import numpy as np
import pytest

from pretraining.engine.data import BYTE_EOT, shard_tokens
from scripts.build_k3_pretrain_dataset import StreamingTokenShardWriter
from scripts.filter_encoded_documents import align_view, documents, encoded_kind, filtered_chunks, read_atoms, select, stream_shards, write_shards

RANDOM = random.Random(0)
BLOB = base64.b64encode(RANDOM.randbytes(3000))
UU_LINE = b"M" + bytes(RANDOM.randrange(33, 97) for _ in range(60))


def write_shard(path: Path, atoms: np.ndarray) -> Path:
    with StreamingTokenShardWriter(path) as writer:
        writer.append(atoms)
    return path


def atoms_of(*docs: bytes) -> np.ndarray:
    out = [BYTE_EOT]
    for doc in docs:
        out += [*doc, BYTE_EOT]
    return np.asarray(out, dtype=np.uint16)


@pytest.mark.parametrize(
    "body, kind",
    [
        (b"An ordinary paragraph of English prose.\n" * 20, None),
        (b"", None),
        ("多语言文本应该保留。".encode() * 40, None),
        (b"\n".join([UU_LINE] * 40), "uuencode"),
        (BLOB, "base64"),
        # Not base64: no letters of either case, or only one case.
        (b"3141592653589793238462643383279502884197169399375105820974944592" * 8, None),
        (b"abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnop" * 8, None),
        # A git-lfs pointer is half hash, and a post that quotes a blob is mostly text.
        (b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"7ead3448b61b" * 6 + b"\nsize 1234\n", None),
        (b"Here is the key I was given and my question about it.\n" * 30 + BLOB[:400], None),
    ],
)
def test_encoded_kind(body, kind):
    assert encoded_kind(body) == kind


def test_select_finds_documents_across_a_shard_boundary(tmp_path):
    uu = b"\n".join([UU_LINE] * 10)
    text = b"plain text here"
    atoms = atoms_of(text, uu, text, BLOB[:256], text)
    cut = 1 + len(text) + 1 + 20  # inside the uuencoded document
    paths = [write_shard(tmp_path / "a.bin", atoms[: cut + 1]), write_shard(tmp_path / "b.bin", atoms[cut:])]
    removed, count = select(paths, overlap=1)
    assert count == 5
    assert [(r["ordinal"], r["kind"]) for r in removed] == [(1, "uuencode"), (3, "base64")]
    spans = [(r["start"], r["end"]) for r in removed]
    assert read_atoms(paths, 1, spans)[0].tobytes() == np.frombuffer(uu, dtype=np.uint8).astype(np.uint16).tobytes()
    stream = np.concatenate(list(filtered_chunks(paths, 1, spans)))
    assert np.array_equal(stream, atoms_of(text, text, text))


def test_align_view_merges_a_document_that_quotes_the_end_of_text_token():
    spans = [(1, 3), (4, 9), (10, 12), (13, 20)]
    # The second byte document is 5 + 13 + 2 bytes, split at its literal.
    assert align_view([2, 20, 7], spans, [2, 5, 2, 7]) == [(1, 3), (4, 12), (13, 20)]


@pytest.mark.parametrize(
    "byte_lengths, token_lengths",
    [([2, 8], [2, 5]), ([2], [2, 5]), ([2, 5, 1], [2, 5])],
    ids=["length_differs", "view_runs_past", "view_ends_early"],
)
def test_align_view_refuses_views_that_do_not_match(byte_lengths, token_lengths):
    with pytest.raises(ValueError):
        align_view(byte_lengths, [(0, 2), (3, 8)], token_lengths)


def test_documents_lists_each_closed_nonempty_document():
    atoms = np.concatenate((atoms_of(b"ab", b"cde"), np.asarray([9, 9], dtype=np.uint16)))
    assert list(documents([atoms[:4], atoms[4:]], BYTE_EOT)) == [(1, 3), (4, 7)]


@pytest.mark.parametrize("overlap", [0, 1])
def test_write_shards_keeps_the_loader_layout(tmp_path, overlap):
    atoms = np.arange(25, dtype=np.uint16)
    pieces = np.split(atoms, [3, 4, 17])
    shards = write_shards(pieces, tmp_path, 10, overlap)
    paths = [tmp_path / f"fineweb_train_{s['index']:06d}.bin" for s in shards]
    assert [s["tokens"] for s in shards] == ([10, 10, 5] if not overlap else [11, 11, 5])
    for s, path in zip(shards, paths):
        assert shard_tokens(path).size == s["tokens"]
    assert np.array_equal(np.concatenate(list(stream_shards(paths, overlap))), atoms)


def test_write_shards_leaves_no_empty_last_shard(tmp_path):
    shards = write_shards([np.arange(21, dtype=np.uint16)], tmp_path, 10, 1)
    assert [s["tokens"] for s in shards] == [11, 11]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fineweb_train_000000.bin", "fineweb_train_000001.bin"]
