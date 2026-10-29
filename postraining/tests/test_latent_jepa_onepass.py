"""CPU metadata/ledger tests only; actual models/gradients belong in queued CUDA tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from postraining.latent_jepa.sft_onepass import (Exposure, batch_ranges, digest_ids, gold_batch,
                                                make_plan, question_id)



class Rows:
    def __init__(self, questions, answers=None):
        self.questions, self.answers = questions, answers or ["1"] * len(questions)

    def __len__(self):
        return len(self.questions)


def test_question_identity_ignores_whitespace_unicode_and_module():
    assert question_id("  café\n test ") == question_id("cafe\u0301 test")
    assert question_id("abc") != question_id("abd")


def test_plan_excludes_full_heldout_deduplicates_and_rejects_conflicting_answers():
    train = Rows(["a", "a ", "b", "c", "c", "d", "e"], ["1", "1", "2", "3", "4", "5", "6"])
    plan = make_plan(train, [Rows(["b"]), Rows(["d"])], subset=2, seed=1)
    assert set(plan.ids) == {question_id("a"), question_id("e")}
    assert plan.counts["eligible_input"] == 7
    assert plan.counts["duplicate_question_rows"] == 2
    assert plan.counts["conflicting_answer_questions"] == 1
    assert plan.counts["excluded_heldout_overlap"] == 2
    assert plan.counts["eligible_unique_disjoint"] == 2
    assert set(plan.indices) == {0, 6}


def test_subset_selection_and_order_independent_of_input_order_and_model():
    questions = [f"question {i}" for i in range(30)]
    first = make_plan(Rows(questions), [], subset=17, seed=4)
    shuffled = make_plan(Rows(questions[::-1]), [], subset=17, seed=4)
    assert first.ids == shuffled.ids
    assert first.contract()["dataset_sha256"] == shuffled.contract()["dataset_sha256"]
    assert first.contract()["order_sha256"] == shuffled.contract()["order_sha256"]
    other = make_plan(Rows(questions), [], subset=17, seed=5)
    assert first.ids != other.ids
    with pytest.raises(ValueError, match="exceeds"):
        make_plan(Rows(questions), [], subset=31, seed=0)


def test_a_prefix_plan_opens_with_the_shorter_plan_in_its_order():
    questions = [f"question {i}" for i in range(30)]
    short = make_plan(Rows(questions), [], subset=12, seed=4)
    full = make_plan(Rows(questions), [], subset=None, seed=4, prefix=12)
    assert full.ids[:12] == short.ids and sorted(full.indices) == list(range(30))
    assert full.contract()["prefix"]["order_sha256"] == short.contract()["order_sha256"]


def test_complete_pass_uses_tail_and_never_silently_truncates():
    assert batch_ranges(10, 4, 3) == [(0, 4), (4, 8), (8, 10)]
    assert len(batch_ranges(64000, 64, 1000)) == 1000
    with pytest.raises(ValueError, match="truncate"):
        batch_ranges(64001, 64, 1000)
    with pytest.raises(ValueError):
        batch_ranges(0, 4, 1000)


def test_ledger_rejects_duplicates_replay_reorder_and_incomplete_pass():
    with pytest.raises(ValueError, match="duplicate"):
        Exposure(["a", "a"])
    ledger = Exposure(["a", "b", "c"])
    ledger.accept(["a", "b"])
    for bad in (["a"], ["c", "d"], []):
        with pytest.raises(ValueError):
            ledger.accept(bad)
    with pytest.raises(ValueError, match="incomplete"):
        ledger.finish()
    ledger.accept(["c"])
    audit = ledger.finish()
    assert audit["optimizer_example_exposures"] == audit["unique_optimizer_examples"] == 3
    assert audit["duplicate_optimizer_exposures"] == 0
    assert audit["optimizer_updates"] == 2
    assert audit["dataset_passes"] == 1
    with pytest.raises(ValueError):
        ledger.accept(["c"])


def test_gold_padding_respects_per_episode_length_and_targets_only_answer():
    class GoldRows:
        vocab = SimpleNamespace(pad=99, end_answer=98)
        answer_ids = [np.array([7]), np.array([8, 9, 10, 11])]

        def __len__(self):
            return 2

        def prompt(self, i, slots):
            return [[1, 2, 3, 4], [5]][i]

    # Independent max(prompt)+max(answer) would be 9; each complete sequence fits 6.
    tokens, valid, targets = gold_batch(GoldRows(), 0, 6, "cpu")
    assert tokens.tolist() == [[1, 2, 3, 4, 7, 98], [5, 8, 9, 10, 11, 98]]
    assert valid.all()
    assert targets.tolist() == [[False, False, False, True, True], [True, True, True, True, True]]
    with pytest.raises(ValueError, match="exceeds"):
        gold_batch(GoldRows(), 0, 5, "cpu")


def test_digest_binds_both_order_and_example_boundary():
    assert digest_ids(["a", "b"]) != digest_ids(["b", "a"])
    assert digest_ids(["ab", "c"]) != digest_ids(["a", "bc"])
