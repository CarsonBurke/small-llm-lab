from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pretraining import task_benchmark as tb
from pretraining.engine.data import BYTE_EOT, GPT2_EOT

ROOT = Path("data/task_benchmark")


def item(answers=(" yes", " no"), label=0) -> tb.Item:
    return tb.Item(("Is it?",) * len(answers), answers, label)


def test_byte_row_scores_exactly_the_answers_bytes():
    rows = tb.rows_of([item()], tb.byte_atoms)
    ((part, inputs, targets),) = list(tb.batches(rows[:1], (16,), 16))
    assert part == rows[:1]
    assert inputs[0, 0] == BYTE_EOT
    scored = targets[0][targets[0] >= 0]
    assert bytes(scored.tolist()) == b" yes"
    # Each scored target is the input one position later: causal, and nothing else is read.
    n = len(rows[0].atoms) - 1
    assert (targets[0, :n][targets[0, :n] >= 0] == np.array(rows[0].atoms[1:])[targets[0, :n] >= 0]).all()


def test_token_atoms_split_at_the_first_token_reaching_the_answer():
    table = {1: 2, 2: 3, 3: 1, 4: 4}
    encode = lambda text: [1, 2, 3, 4]
    ids, first, straddling = tb.token_atoms(encode, table.__getitem__, "Is it?", " yes")
    assert ids == (GPT2_EOT, 1, 2, 3, 4) and first == 4 and not straddling


def test_token_atoms_report_a_token_crossing_the_boundary():
    table = {1: 2, 2: 3, 3: 5}
    ids, first, straddling = tb.token_atoms(lambda text: [1, 2, 3], table.__getitem__, "Is it?", " yes")
    assert first == 3 and straddling


def test_batches_cover_every_row_and_refuse_what_cannot_fit():
    rows = tb.rows_of([item(), item((" a", " b", " c"), 2)], tb.byte_atoms)
    seen = [row for part, _, _ in tb.batches(rows, (8, 16), 32) for row in part]
    assert sorted((r.question, r.choice) for r in seen) == sorted((r.question, r.choice) for r in rows)
    with pytest.raises(ValueError):
        list(tb.batches(rows, (4,), 8))


def scores(bits, size, label) -> tb.Scores:
    return tb.Scores(np.array(bits, float), np.array(size, float), np.array(label), 0, 0)


def test_metrics_read_the_right_choice():
    s = scores([[1.0, 3.0], [8.0, 2.0]], [[1.0, 1.0], [4.0, 1.0]], [0, 0])
    assert s.correct.tolist() == [1.0, 0.0]
    # Per byte, the long second-question answer wins: 2 bits a byte, tied, argmin takes the first.
    assert s.correct_per_byte.tolist() == [1.0, 1.0]
    assert tb.soft_bpb(s.answer_bits, s.label_bytes) == pytest.approx(9 / 5)


def test_posterior_bits_are_the_choice_distributions_cross_entropy():
    s = scores([[1.0, 1.0], [0.0, 2.0]], [[1.0, 1.0], [1.0, 1.0]], [0, 1])
    p = 0.25 / 1.25  # second choice of the second question
    assert s.posterior_bits == pytest.approx([1.0, -math.log2(p)])


def test_narrower_questions_never_choose_a_missing_choice():
    s = scores([[3.0, 2.0, float("nan")]], [[1.0, 1.0, float("nan")]], [1])
    assert s.correct.tolist() == [1.0]
    assert s.posterior_bits.tolist() == pytest.approx([-math.log2(0.25 / (0.25 + 0.125))])


def test_paired_interval_is_zero_for_identical_columns():
    a = np.array([1.0, 0.0, 1.0, 1.0])
    assert tb.paired_interval(a, a.copy(), np.mean, 0) == [0.0, 0.0]


def test_generated_tasks_have_their_answer_among_the_choices_and_are_deterministic():
    one, two = tb.generated_tasks(7), tb.generated_tasks(7)
    assert one == two
    for items in one.values():
        for it in items:
            assert len(set(it.answers)) == len(it.answers)
    assert all(" Paris" in it.answers[it.label] for it in one["basic_capitals"] if "France" in it.prompts[0])
    word = next(iter(one["basic_repeated_word"]))
    assert word.answers[word.label].strip() in word.prompts[0]
    assert all(it.answers[it.label].strip() in it.prompts[0] for it in one["basic_digit_blocks"])


def test_shots_show_only_correct_answers_and_keep_the_question_last():
    shot = tb.Item(("Q1",) * 2, (" right", " wrong"), 0)
    out = tb.with_shots(item(), [shot])
    assert out.prompts[0] == "Q1 right\n\nIs it?"
    assert out.answers == item().answers


@pytest.mark.skipif(not ROOT.exists(), reason="needs scripts/fetch_task_benchmark.py")
def test_every_real_task_loads_and_its_answers_start_at_a_boundary():
    tasks = tb.load_tasks(ROOT, 5, 50, 1337)
    assert len(tasks) == len(tb.SOURCES) + 5
    atoms = tb.gpt2_atoms()
    for name, items in tasks.items():
        assert items, name
        rows = tb.rows_of(items, atoms)
        crossing = sum(row.straddling for row in rows) / len(rows)
        assert crossing < 0.05, (name, crossing)
        assert max(len(r.atoms) for r in rows) <= tb.TOKEN_LENGTHS[-1] + 1
        assert max(len(r.atoms) for r in tb.rows_of(items, tb.byte_atoms)) <= tb.BYTE_LENGTHS[-1] + 1
