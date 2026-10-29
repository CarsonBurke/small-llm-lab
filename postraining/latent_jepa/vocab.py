"""Vocabularies for real text: the episode specials plus either UTF-8 bytes
or a small byte-level BPE.

``Bytes``: ids 0-255 are bytes. 256-260 and PAD match the byte-diffusion
atomic id manifest (``pretraining/byte_diffusion/data.py``), so byte corpora
built for it read the same; 261 (its MASK) is unused here and SLOT is a
thinking slot with no token target.

``BPE``: a byte-level BPE (``tokenizer.json``, trained by
``build_token_corpus.py``) whose pre-tokenizer splits every digit into its
own piece, so a number is always one token per digit; the specials take the
ids after the BPE's own. The tokenizer knows no specials, so literal text
such as ``"<think>"`` always stays its text: specials are only ever inserted
structurally, in both vocabularies.

Every vocabulary decodes strictly: an id sequence is text only if it holds no
special and its bytes are valid UTF-8.
"""

from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path

# The byte vocabulary's ids (byte corpora, ``build_corpus.py``).
BYTES = 256
EOT = 256  # starts every segment (document or episode); BOS and document end
THINK, END_THINK, ANSWER, END_ANSWER = 257, 258, 259, 260
PAD = 262
SLOT = 263
VOCAB = 264
SCHEMA = "latent_jepa_bytes/v1"
BPE_SCHEMA = "latent_jepa_bpe/v1"
SPECIALS = ("eot", "think", "end_think", "answer", "end_answer", "pad", "slot")
NAMES = {"eot": "<eot>", "think": "<think>", "end_think": "</think>", "answer": "<answer>",
         "end_answer": "</answer>", "pad": "<pad>", "slot": "<slot>"}


class Vocabulary:
    """Specials as attributes (``eot`` .. ``slot``), ``size``, and the text
    codec. Subclasses set ``text_ids`` (ids below it are text) and implement
    ``encode``/``token_bytes``."""

    size: int
    text_ids: int
    eot: int
    think: int
    end_think: int
    answer: int
    end_answer: int
    pad: int
    slot: int

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def token_bytes(self, i: int) -> bytes:
        raise NotImplementedError

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def contract(self) -> dict:
        raise NotImplementedError

    @cached_property
    def byte_lengths(self) -> list[int]:
        """UTF-8 bytes per id, a special counting as one: the denominator of
        bits per byte, so the byte vocabulary's bpb is its per-token bits and
        any two vocabularies' bpb compare on the same text."""
        return [len(self.token_bytes(i)) if i < self.text_ids else 1 for i in range(self.size)]

    @cached_property
    def special_names(self) -> dict[int, str]:
        return {getattr(self, name): NAMES[name] for name in SPECIALS}

    def decode(self, ids) -> str | None:
        """Strict: the text of ``ids``, or None if one is a special or the
        bytes are not valid UTF-8."""
        if any(not 0 <= i < self.text_ids for i in ids):
            return None
        try:
            return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None

    def render(self, ids) -> str:
        """Human-readable text: text decoded with replacement, specials named."""
        out, run = [], bytearray()
        for i in ids:
            if 0 <= i < self.text_ids:
                run += self.token_bytes(i)
                continue
            out.append(run.decode("utf-8", errors="replace"))
            run = bytearray()
            out.append(self.special_names.get(i, f"<{i}>"))
        out.append(run.decode("utf-8", errors="replace"))
        return "".join(out)


class Bytes(Vocabulary):
    size, text_ids = VOCAB, BYTES
    eot, think, end_think, answer, end_answer, pad, slot = EOT, THINK, END_THINK, ANSWER, END_ANSWER, PAD, SLOT

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="strict"))

    def encode_batch(self, texts: list[str]) -> list[bytes]:
        """UTF-8 bytes per text (a sequence of byte ids, without a list of
        Python ints per text)."""
        return [t.encode("utf-8", errors="strict") for t in texts]

    def token_bytes(self, i: int) -> bytes:
        return bytes((i,))

    def contract(self) -> dict:
        return {"schema": SCHEMA, "vocab": VOCAB, "eot": EOT, "think": THINK, "end_think": END_THINK,
                "answer": ANSWER, "end_answer": END_ANSWER, "pad": PAD, "slot": SLOT}


def _byte_level_alphabet() -> dict[str, int]:
    """GPT-2's byte-to-printable-character map, inverted (the alphabet of a
    byte-level BPE's vocabulary strings)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = {}, 0
    for b in range(256):
        if b in keep:
            chars[chr(b)] = b
        else:
            chars[chr(256 + extra)] = b
            extra += 1
    return chars


class BPE(Vocabulary):
    """A byte-level BPE from ``tokenizer.json``; specials follow its ids."""

    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.tokenizer = Tokenizer.from_file(str(self.path))
        if self.tokenizer.get_added_tokens_decoder():
            raise ValueError(f"{self.path}: the BPE must not define special tokens")
        self.text_ids = self.tokenizer.get_vocab_size(with_added_tokens=False)
        for offset, name in enumerate(SPECIALS):
            setattr(self, name, self.text_ids + offset)
        self.size = self.text_ids + len(SPECIALS)
        alphabet = _byte_level_alphabet()
        pieces = sorted(self.tokenizer.get_vocab(with_added_tokens=False).items(), key=lambda kv: kv[1])
        if [i for _, i in pieces] != list(range(self.text_ids)):
            raise ValueError(f"{self.path}: BPE ids are not 0..{self.text_ids - 1}")
        self.table = [bytes(alphabet[c] for c in piece) for piece, _ in pieces]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def token_bytes(self, i: int) -> bytes:
        return self.table[i]

    def contract(self) -> dict:
        return {"schema": BPE_SCHEMA, "vocab": self.size, "text_ids": self.text_ids, "tokenizer_sha256": self.sha256,
                **{name: getattr(self, name) for name in SPECIALS}}


def from_contract(contract: dict, root: Path) -> Vocabulary:
    """The vocabulary a corpus manifest records (a BPE's ``tokenizer.json``
    sits in the corpus root), checked against that record."""
    if contract.get("schema") == SCHEMA:
        vocab = Bytes()
    elif contract.get("schema") == BPE_SCHEMA:
        vocab = BPE(Path(root) / "tokenizer.json")
    else:
        raise ValueError(f"unknown vocabulary schema {contract.get('schema')!r}")
    if vocab.size > 2 ** 16:
        raise ValueError(f"{vocab.size} ids do not fit the corpus's uint16 streams")
    if vocab.contract() != contract:
        raise ValueError(f"{root}: the vocabulary does not match the manifest's record")
    return vocab
