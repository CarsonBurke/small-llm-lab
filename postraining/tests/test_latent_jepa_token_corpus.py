from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("tokenizers")

from postraining.latent_jepa import build_token_corpus as btc  # noqa: E402
from postraining.latent_jepa import vocab as V  # noqa: E402
from postraining.latent_jepa.build_corpus import encode_documents  # noqa: E402
from postraining.latent_jepa.text import TextCorpus, sha256_file  # noqa: E402

WORDS = ["the", "derivative", "of", "sum", "théorème", "x", "equals", "prime", "factor", "λ", "and", "integer"]


def parent_corpus(root):
    root.mkdir()
    rng = np.random.default_rng(0)

    def text(n):
        parts = [WORDS[i] if i < len(WORDS) else str(int(rng.integers(0, 10 ** 6))) for i in rng.integers(0, 16, n)]
        return " ".join(parts) + ("\n" if rng.random() < 0.3 else ".")

    np.save(root / "web_train.npy", encode_documents([text(int(rng.integers(5, 80))) for _ in range(300)]))
    np.save(root / "web_val.npy", encode_documents([text(int(rng.integers(5, 80))) for _ in range(20)]))
    rows = []
    for split in ("train", "dev", "sealed"):
        for i in range(60):
            a, b = int(rng.integers(0, 10 ** 4)), int(rng.integers(0, 10 ** 4))
            rows.append({"problem_id": f"{split}{i}", "module": f"m{i % 3}", "split": split,
                         "question": f"What is {a} + {b}? ({WORDS[i % len(WORDS)]})", "answer": str(a + b),
                         "gradable": i % 3 != 2})
    pd.DataFrame(rows).to_parquet(root / "dm.parquet")
    outputs = {f: {"sha256": sha256_file(root / f), "bytes": (root / f).stat().st_size}
               for f in ("web_train.npy", "web_val.npy", "dm.parquet")}
    (root / "manifest.json").write_text(json.dumps({"schema": btc.PARENT_SCHEMA, "vocab": V.Bytes().contract(),
                                                    "outputs": outputs}))
    return root


@pytest.fixture(scope="module")
def corpora(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("token_corpus")
    parent = parent_corpus(tmp / "parent")
    out = tmp / "tokens"
    manifest = btc.build(parent, out, text_ids=320, web_sample_bytes=10 ** 6, dm_sample_rows=100, seed=0, seq_len=64)
    return parent, out, manifest


def test_bpe_splits_digits_and_reserves_specials(corpora):
    _, out, manifest = corpora
    bpe = V.BPE(out / "tokenizer.json")
    assert manifest["vocab"] == bpe.contract() and bpe.text_ids <= 320
    assert [bpe.eot, bpe.slot] == [bpe.text_ids, bpe.text_ids + len(V.SPECIALS) - 1]
    assert bpe.encode("12345") == [bpe.encode(d)[0] for d in "12345"]
    # A literal special's text stays text.
    ids = bpe.encode("<think>")
    assert all(i < bpe.text_ids for i in ids) and bpe.decode(ids) == "<think>"
    assert bpe.decode([*bpe.encode("é"), bpe.answer]) is None
    assert sum(bpe.byte_lengths[i] for i in bpe.encode("théorème")) == len("théorème".encode())


def test_token_corpus_holds_the_parents_text(corpora):
    parent, out, _ = corpora
    c = TextCorpus(out, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=1, seed=0)
    p = TextCorpus(parent, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=1, seed=0)
    assert isinstance(c.vocab, V.BPE)
    for name in ("web_train.npy", "web_val.npy"):
        tokens, raw = np.load(out / name), np.load(parent / name)
        assert (tokens == c.vocab.eot).sum() == (raw == V.EOT).sum() and tokens[0] == c.vocab.eot
        assert c.vocab.render(tokens.tolist()).replace("<eot>", "\0") == V.Bytes().render(raw.tolist()).replace(
            "<eot>", "\0")
    for split in ("train", "dev", "sealed"):
        eps, ref = c.splits[split], p.splits[split]
        assert eps.questions == ref.questions and eps.answers == ref.answers
        for i in range(len(eps)):
            assert c.vocab.decode(eps.question_ids[i]) == eps.questions[i]
            assert c.vocab.decode(eps.answer_ids[i]) == eps.answers[i]
        assert (eps.lengths(1) < ref.lengths(1)).all()


def test_token_corpus_batches_and_verification(corpora):
    _, out, manifest = corpora
    c = TextCorpus(out, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=1, seed=0)
    b = c.batches(8, 2, "cpu")
    assert int(b["tokens"].max()) < c.vocab.size
    assert torch.equal(b["valid"], b["tokens"] != c.vocab.pad)
    dm = b["tokens"][:, :4].reshape(-1, 64)
    assert (dm[:, 0] == c.vocab.eot).all()
    for row in dm.tolist():
        assert row.count(c.vocab.eot) == row.count(c.vocab.end_answer) >= 1
    assert set(manifest["outputs"]) == {"tokenizer.json", "web_train.npy", "web_val.npy", "dm.parquet",
                                        "dm_question_ids.npy", "dm_question_offsets.npy", "dm_answer_ids.npy",
                                        "dm_answer_offsets.npy"}
    with pytest.raises(SystemExit):
        btc.build(out.parent / "parent", out, text_ids=320, web_sample_bytes=10 ** 6, dm_sample_rows=100, seed=0,
                  seq_len=64)


def test_with_eot_and_byte_table_round_trip(corpora):
    flat = np.array([5, 6, 7, 8], dtype=np.uint16)
    assert btc.with_eot(flat, np.array([1, 0, 3]), 99).tolist() == [99, 5, 99, 99, 6, 7, 8]
    bpe = V.BPE(corpora[1] / "tokenizer.json")
    ids, lengths = btc.encode_checked(bpe, btc.ByteTable(bpe), ["ab 12", "", "théorème", ""])
    assert lengths.tolist()[1::2] == [0, 0] and bpe.decode(ids.tolist()) == "ab 12théorème"


def test_paired_validation_holds_the_same_text(corpora):
    parent, out, _ = corpora
    kw = dict(seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=1, seed=0)
    panels = [TextCorpus(root, **kw) for root in (parent, out)]
    texts = []
    for c in panels:
        b = c.paired_validation(16, "cpu")
        assert (b["tokens"][:, 0] == c.vocab.eot).all() and (b["segments"][b["valid"]] == 1).all()
        rows = []
        for ids, paired in zip(b["tokens"].tolist(), b["paired"].tolist()):
            rows.append(c.vocab.render([t for t, p in zip(ids, paired) if p]))
        texts.append(rows)
    assert texts[0] == texts[1]
    bench = [c.splits["dev"].fitting_as_bytes(64, 1).panel(4, 0).questions for c in panels]
    assert bench[0] == bench[1]
