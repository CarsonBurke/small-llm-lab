"""The iterated-lookup positive control: answers are f^n(x), problems are
unique across splits, and the corpus loads and batches as a DeepMind-only
byte corpus."""

from __future__ import annotations

import pandas as pd

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.build_iterate_corpus import HOPS, LETTERS, main
from postraining.latent_jepa.text import TextCorpus


def test_answers_follow_the_permutation_and_problems_are_unique(tmp_path):
    main(["--out", str(tmp_path / "c"), "--train", "3000", "--dev", "500", "--sealed", "500"])
    frame = pd.read_parquet(tmp_path / "c" / "dm.parquet")
    assert frame["question"].is_unique and frame["split"].value_counts().to_dict() == {
        "train": 3000, "dev": 500, "sealed": 500}
    for q, a, m in zip(frame["question"], frame["answer"], frame["module"]):
        table, x, n = q.split(" ")
        f, x, n = table[2:], x[2:], int(n[2:])
        assert sorted(f) == list(LETTERS) and m == f"iterate__hops_{n:02d}" and n in HOPS
        for _ in range(n):
            x = f[LETTERS.index(x)]
        assert a == x
        y, seen = f[0], {"a"}  # one 12-cycle
        while y not in seen:
            seen.add(y); y = f[LETTERS.index(y)]
        assert len(seen) == len(LETTERS) and a != q.split(" ")[1][2:]
    assert set(frame["module"]) == {f"iterate__hops_{n:02d}" for n in HOPS}
    c = TextCorpus(tmp_path / "c", seq_len=128, dm_fraction=1.0, gradable_weight=2.0, slots=8, seed=0,
                   slot_sampling="mixed")
    b = c.batches(16, 2, "cpu")
    assert (b["tokens"][..., 0] == V.EOT).all() and (b["regions"] >= 1).any()
    assert c.validation(16, "cpu")["tokens"].shape == (16, 128)
    assert c.paired_validation(16, "cpu")["tokens"].shape == (16, 128)


def test_row_episodes_caps_and_matches_exposure_across_slot_counts(tmp_path):
    main(["--out", str(tmp_path / "c"), "--train", "3000", "--dev", "500", "--sealed", "500"])
    counts = []
    for slots, sampling in ((0, "fixed"), (8, "mixed")):
        c = TextCorpus(tmp_path / "c", seq_len=128, dm_fraction=1.0, gradable_weight=2.0, slots=slots, seed=0,
                       slot_sampling=sampling, row_episodes=3)
        assert c.contract()["row_episodes"] == 3
        per_row = (c.batches(16, 2, "cpu")["tokens"] == V.EOT).sum(-1)
        counts.append(per_row)
    assert all(bool((n == 3).all()) for n in counts)  # every row holds exactly the cap in both arms
    uncapped = TextCorpus(tmp_path / "c", seq_len=128, dm_fraction=1.0, gradable_weight=2.0, slots=0, seed=0)
    assert "row_episodes" not in uncapped.contract()
    assert int((uncapped.batches(16, 2, "cpu")["tokens"] == V.EOT).sum(-1).min()) > 3
