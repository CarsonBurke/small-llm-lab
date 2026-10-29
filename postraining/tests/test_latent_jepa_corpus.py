"""CPU tests for the latent-JEPA byte corpus builder (synthetic inputs only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from postraining.latent_jepa import build_corpus as bc
from postraining.latent_jepa import vocab

LONG_Q = b"What is the remainder when 98765 is divided by 4321?"   # >= 32 bytes
SHORT_Q = b"Calculate 71 + -894."                                   # 20 bytes: unprotected
SHORT_EXACT_Q = b"Solve 37*q + 1491 = 2134."                       # 25 bytes: exact match


def _scan(index: bc.DecontamIndex, docs: list[bytes], rule: str = "full_question") -> list[bool]:
    data, starts = bc._concat(docs)
    masks, _ = index.scan(data, starts)
    return masks[rule].tolist()


def test_window_hashes_match_scalar_reference():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, size=300, dtype=np.uint8)
    hashes = bc.window_hashes(data, 32)
    assert hashes.size == 300 - 31
    for i in (0, 1, 77, 268):
        assert int(hashes[i]) == bc.bytes_hash(data[i:i + 32].tobytes())
    # Position independence: the same window hashes the same anywhere.
    shifted = bc.window_hashes(np.concatenate([np.zeros(5, np.uint8), data]), 32)
    np.testing.assert_array_equal(shifted[5:], hashes)


def test_window_rule_finds_embedded_shingle_and_short_question_without_near_miss():
    index = bc.DecontamIndex([LONG_Q, SHORT_Q, SHORT_EXACT_Q], window=32, min_short=24,
                             template_min_questions=0, modules=["m_long", "m_short", "m_exact"])
    assert index.n_unprotected == 1 and index.unprotected_by_module == {"m_short": 1}
    assert index.n_short == 1 and index.n_long == 1
    shingle = LONG_Q[10:42]
    near_miss = bytearray(shingle)
    near_miss[16] ^= 1
    docs = [
        b"intro text " + shingle + b" trailing text",                   # embedded 32-byte window
        b"prefix " + SHORT_EXACT_Q + b" suffix",                         # exact short question
        b"prefix " + bytes(near_miss) + b" suffix",                      # one bit off
        b"prefix " + SHORT_EXACT_Q[:-1] + b"! suffix",                   # short question altered
        b"we computed " + SHORT_Q + b" twice",                           # unprotected short question
        b"clean document about geometry",
    ]
    assert _scan(index, docs, "strict_window") == [True, True, False, False, False, False]
    # The applied rule needs a whole question: the bare shingle is not one.
    assert _scan(index, docs) == [False, True, False, False, False, False]


def test_full_question_rule_drops_verbatim_copies_only():
    index = bc.DecontamIndex([LONG_Q, SHORT_EXACT_Q], window=32, min_short=24)
    docs = [
        b"Homework 3. " + LONG_Q + b" Show your work.",                  # verbatim long question
        b"Homework 3. " + LONG_Q[:-1] + b"!",                            # one byte different
        b"Problem: " + LONG_Q[:40] + b" ... and so on",                  # partial copy
        LONG_Q,                                                          # the whole document
        b"xx" + SHORT_EXACT_Q,                                           # verbatim short question
    ]
    assert _scan(index, docs) == [True, False, False, True, True]
    data, starts = bc._concat(docs)
    _, details = index.scan(data, starts)
    assert details["questions"] == {0: 2, 1: 1}


def test_full_question_rule_ignores_matches_crossing_document_boundaries():
    index = bc.DecontamIndex([LONG_Q], window=32, min_short=24)
    assert len(LONG_Q) < 2 * 32
    docs = [b"aaa" + LONG_Q[:26], LONG_Q[26:] + b"bbb"]          # neither half holds a full window
    assert _scan(index, docs) == [False, False]
    assert _scan(index, docs, "strict_window") == [False, False]


def test_template_phrase_doc_is_kept_and_verbatim_question_is_dropped():
    template = b"What is the greatest common divisor of "
    questions = [template + f"{100 + 37 * i} and {77 + 13 * i}?".encode() for i in range(20)]
    # Generic prose trips the strict window rule; with a small number it also
    # survives the template threshold (few questions share "divisor of 1").
    # Neither is a question copy, so only the verbatim copy is dropped.
    doc_generic = b"Recall: what " + template[5:] + b"x and y is the largest d."
    doc_number = b"Recall: what " + template[5:] + b"10 and 15 is 5."
    doc_copied = b"Copied: " + questions[3] + b" Answer below."
    docs = [doc_generic, doc_number, doc_copied]
    index = bc.DecontamIndex(questions, template_min_questions=16)
    assert _scan(index, docs, "strict_window") == [True, True, True]
    assert _scan(index, docs, "template") == [False, True, True]
    assert _scan(index, docs) == [False, False, True]
    described = index.template_windows()
    assert described["count"] > 0
    assert described["top"][0]["questions"] == 20
    assert all(item["window"].encode() in template for item in described["top"])


def test_full_question_rule_handles_shared_generator_keys():
    # Questions that are substrings of one another share windows; every one
    # contained in the document must be found through its own rarest window.
    base = b"Let k be the sum of 12345 and 67890 today."
    questions = [base, base + b" Is k even?", b"Q: " + base]
    index = bc.DecontamIndex(questions, window=32, min_short=24)
    data, starts = bc._concat([b"zz " + questions[1] + b" zz", b"zz " + questions[2]])
    masks, details = index.scan(data, starts)
    assert masks["full_question"].tolist() == [True, True]
    assert set(details["questions"]) == {0, 1, 2}


def test_episode_overhead_matches_text_contract():
    text = pytest.importorskip("postraining.latent_jepa.text")
    question, answer = "What is 3 + 4?", "7"
    ids, _ = text.episode_ids(vocab.Bytes(), vocab.Bytes().encode(question), vocab.Bytes().encode(answer), 0)
    assert len(ids) == len(question.encode()) + len(answer.encode()) + bc.EPISODE_OVERHEAD


def test_dev_split_is_deterministic_and_disjoint():
    pids = [bc.problem_id(f"What is {i} + {i * 7}?") for i in range(5000)]
    dev = {p for p in pids if bc.is_dev(p, 64)}
    again = {p for p in pids if bc.is_dev(p, 64)}
    assert dev == again
    assert 30 < len(dev) < 130            # about 1/64
    assert dev.isdisjoint(set(pids) - dev)
    assert bc.problem_id("abc") == hashlib.sha256(b"abc").hexdigest()


def test_document_encoding_starts_with_eot_and_round_trips():
    texts = ["hello", "", "naïve ∑ — 数学", "line\nbreak"]
    stream = bc.encode_documents(texts)
    assert stream.dtype == np.uint16 and stream[0] == vocab.EOT
    assert int((stream == vocab.EOT).sum()) == len(texts)
    assert stream.max() <= vocab.EOT
    assert bc.decode_documents(stream) == texts


# --------------------------------------------------------------------------- #
# End-to-end mini build
# --------------------------------------------------------------------------- #

GRADABLE = ("arithmetic__add_or_sub", "numbers__gcd")
NON_GRADABLE = "polynomials__expand"


def _write_module(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{q}\n{a}\n" for q, a in pairs))


def _fake_dm(root: Path) -> dict:
    sealed_add = [(f"What is {a} plus {3 * a + 1} in total, please?", str(4 * a + 1)) for a in range(100, 140)]
    sealed_gcd = [(f"Calculate the greatest common divisor of {a} and {a + 1}.", "1") for a in range(1000, 1040)]
    train_add = [(f"What is {a} plus {2 * a + 5}?", str(3 * a + 5)) for a in range(300)]
    train_add += [sealed_add[0], sealed_add[1]]                     # overlap with sealed
    train_add += [train_add[0], train_add[5]]                       # exact duplicates
    train_gcd = [(f"Calculate the greatest common divisor of {a} and {a + 1}.", "1") for a in range(10, 310)]
    train_poly = [(f"Expand (x + {a})*(x - {a}).", f"x**2 - {a * a}") for a in range(1, 250)]
    train_poly += [train_gcd[2]]                                    # cross-module duplicate
    _write_module(root / "train-easy" / f"{GRADABLE[0]}.txt", train_add)
    _write_module(root / "train-easy" / f"{GRADABLE[1]}.txt", train_gcd)
    _write_module(root / "train-easy" / f"{NON_GRADABLE}.txt", train_poly)
    _write_module(root / "interpolate" / f"{GRADABLE[0]}.txt", sealed_add)
    _write_module(root / "interpolate" / f"{GRADABLE[1]}.txt", sealed_gcd)
    return {"sealed_add": sealed_add, "sealed_gcd": sealed_gcd}


SHARED = [f"shared document {i}: the same page crawled twice, " * 3 for i in range(20)]


def _fake_web(root: Path, name: str, n_docs: int, contaminant: str | None, seed: int,
              shared_at: range | None = None, internal_dup: bool = False) -> list[Path]:
    rng = np.random.default_rng(seed)
    words = ["alpha", "beta", "gamma", "delta", "ε", "数学", "proof", "lemma", "x^2", "\n"]
    texts = [" ".join(rng.choice(words, size=int(rng.integers(20, 120)))) for _ in range(n_docs)]
    texts[3] = ""
    texts[4] = "   \n "
    if contaminant is not None:
        for i in range(10, n_docs, 7):
            texts[i] = f"Exercise {i}: {contaminant} Show work."
    if shared_at is not None:
        for i, text in zip(shared_at, SHARED):
            texts[i] = text
    if internal_dup:
        texts[121] = texts[120]
    paths = []
    for part in range(2):
        path = root / name / f"part-{part}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        chunk = texts[part::2]
        pq.write_table(pa.table({"text": chunk, "url": [f"u{i}" for i in range(len(chunk))]}), path,
                       row_group_size=50)
        paths.append(path)
    return paths


def _config(tmp_path: Path, out: Path) -> bc.BuildConfig:
    dm = _fake_dm(tmp_path / "dm")
    contaminant = dm["sealed_add"][7][0]
    sources = [
        # Shared pages sit at rows the contaminant does not overwrite.
        bc.WebSource("finemath", _fake_web(tmp_path, "fm", 400, contaminant, 1,
                                           shared_at=range(201, 341, 7)), 0.5),
        bc.WebSource("open_web_math", _fake_web(tmp_path, "owm", 300, None, 2, shared_at=range(50, 70),
                                                internal_dup=True), 0.3),
        bc.WebSource("fineweb_edu", _fake_web(tmp_path, "fwe", 300, None, 3), 0.2),
    ]
    return bc.BuildConfig(out=out, sources=sources, dm_root=tmp_path / "dm", seed=0, train_bytes=60_000,
                          val_bytes_per_source=3_000, dm_cap=250, dev_modulus=8, candidate_margin=0.3,
                          scan_batch_bytes=4096, gradable_modules=GRADABLE, expected_train_modules=3)


def test_build_refuses_existing_output(tmp_path):
    out = tmp_path / "corpus"
    out.mkdir()
    with pytest.raises(FileExistsError):
        bc.build(_config(tmp_path, out))
    assert not (tmp_path / "corpus.partial").exists()


def test_end_to_end_mini_build(tmp_path):
    out = tmp_path / "corpus"
    manifest = bc.build(_config(tmp_path, out))
    assert not (tmp_path / "corpus.partial").exists()
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["schema"] == bc.SCHEMA
    assert on_disk["vocab"] == vocab.Bytes().contract()
    assert set(on_disk["outputs"]) == {"web_train.npy", "web_val.npy", "dm.parquet"}
    for name, rec in on_disk["outputs"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == rec["sha256"]
        assert (out / name).stat().st_size == rec["bytes"]

    # Web streams: uint16, 1-D, no pickle, every document starts with EOT.
    train = np.load(out / "web_train.npy", allow_pickle=False)
    val = np.load(out / "web_val.npy", allow_pickle=False)
    for stream, split in ((train, "train"), (val, "val")):
        assert stream.dtype == np.uint16 and stream.ndim == 1 and stream[0] == vocab.EOT
        docs = bc.decode_documents(stream)
        assert all(d.strip() for d in docs)                 # empty docs dropped
        web = on_disk["web"]
        assert len(docs) == web["streams"][f"web_{split}"]["documents"]
        assert sum(web["sources"][s][split]["documents"] for s in web["sources"]) == len(docs)
    train_docs, val_docs = bc.decode_documents(train), bc.decode_documents(val)
    assert set(train_docs).isdisjoint(val_docs)
    assert len(set(train_docs + val_docs)) == len(train_docs) + len(val_docs)   # content-unique
    dedupe = on_disk["web"]["dedupe"]["by_source"]
    assert dedupe["finemath"] == {"removed": 0, "duplicate_of": {}}
    assert dedupe["open_web_math"] == {"removed": 21, "duplicate_of": {"finemath": 20, "open_web_math": 1}}
    assert dedupe["fineweb_edu"]["removed"] == 0
    fm = on_disk["web"]["sources"]["finemath"]
    assert fm["train"]["bytes"] >= 30_000 and fm["val"]["bytes"] >= 3_000
    dropped = sum(fm["decontam"][s]["dropped_full_question"] for s in ("val", "train"))
    assert 0 < dropped <= sum(fm["decontam"][s]["strict_window_comparison"] for s in ("val", "train"))
    assert on_disk["decontamination"]["applied_rule"] == "full_question"
    assert not any("Exercise:" in d for d in bc.decode_documents(np.concatenate([train, val])))

    # DM splits.
    dm = pq.read_table(out / "dm.parquet").to_pandas()
    assert list(dm.columns) == ["problem_id", "module", "split", "question", "answer", "gradable"]
    ids = {s: set(dm.loc[dm.split == s, "problem_id"]) for s in bc.SPLITS}
    assert ids["train"].isdisjoint(ids["dev"]) and ids["sealed"].isdisjoint(ids["train"] | ids["dev"])
    assert dm.problem_id.is_unique
    assert (dm.problem_id == dm.question.map(bc.problem_id)).all()
    non_sealed = dm[dm.split != "sealed"]
    assert (non_sealed.split.eq("dev") == non_sealed.problem_id.map(lambda p: bc.is_dev(p, 8))).all()
    dmm = on_disk["dm"]
    assert dmm["sealed_overlap_removed"] == 2
    assert dmm["train_easy_duplicates_removed"] == 3
    assert dmm["per_module"][GRADABLE[0]]["capped"] == 250
    assert dmm["per_module"][NON_GRADABLE]["gradable"] is False
    assert dmm["rows"]["sealed"] == 80
    assert set(dmm["answer_alphabet"]) <= set("0123456789-")
    assert dmm["majority_baseline_sealed"][GRADABLE[1]]["accuracy"] == 1.0

    # Rebuilding with the same seed is byte-identical.
    again = bc.build(_config(tmp_path / "again", tmp_path / "again" / "corpus"))
    assert {k: v["sha256"] for k, v in again["outputs"].items()} == \
        {k: v["sha256"] for k, v in manifest["outputs"].items()}
