"""``mech_variables``: the exact intermediates of the thought-mechanism study,
and the capture's pure layout helpers (no model runs here; the capture's
traced-forward parity is checked fail-closed on the GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from postraining.latent_jepa import mech_variables as MV
from postraining.latent_jepa.mech_capture import (
    BENCH_PER_MODULE,
    REGIONS,
    bench_and_extra,
    column_index,
    column_names,
    key_regions,
)
from postraining.latent_jepa.runs import main_checkout
from postraining.latent_jepa.text import think_columns

CORPUS = main_checkout() / "data/datasets/latent_tokens_mathmix_v1/dm.parquet"


def test_place_value_positions_and_distractors():
    p = MV.parse("numbers__place_value", "What is the hundreds digit of 34372?")
    assert p.answer == "3"
    assert p.variables | {} == {"place": 2, "length": 5, "left_index": 2, "digit": 3, "number": "34372",
                                "digits_from_right": [2, 7, 3, 4, 3]}
    assert p.candidates["off_by_one"] == ["4", "7"]
    with pytest.raises(MV.Unparsed):
        MV.parse("numbers__place_value", "What is the thousands digit of 372?")


def test_sort_ranks_order_and_direction():
    p = MV.parse("comparison__sort", "Sort -5, 0.1, 1, 0.08 in descending order.")
    assert p.answer == "1, 0.1, 0.08, -5"
    assert p.variables["descending"] and p.variables["ranks"] == [0, 2, 3, 1]
    assert p.candidates["opposite_direction"] == ["-5, 0.08, 0.1, 1"]
    implicit = MV.parse("comparison__sort", "Sort 3, -0.2, 5.7.")
    assert implicit.answer == "-0.2, 3, 5.7" and not implicit.variables["explicit_direction"]


def test_kth_both_forms():
    p = MV.parse("comparison__kth_biggest", "Which is the third biggest value?  (a) 14  (b) -3/5  (c) -1/2  (d) -0.4")
    assert p.answer == "c" and p.variables["k"] == 3 and p.variables["order"] == [0, 3, 2, 1]
    assert p.candidates["extreme"] == ["a"] and sorted(p.candidates["off_by_one"]) == ["b", "d"]
    q = MV.parse("comparison__kth_biggest", "What is the smallest value in 1/10, 22, 2/15, 1/2?")
    assert q.answer == "1/10" and q.candidates["extreme"] == []


def test_pair_relations():
    assert MV.parse("comparison__pair", "Is 93/26 greater than 3?").answer == "True"
    assert MV.parse("comparison__pair", "Is 123 != 123?").answer == "False"
    p = MV.parse("comparison__pair", "Which is greater: 0 or -7/75?")
    assert p.answer == "0" and p.variables["cmp"] == 1 and p.candidates["opposite"] == ["-7/75"]
    assert MV.parse("comparison__pair", "Is 1304/5 at most as big as 262?").answer == "True"


def test_closest_and_round():
    p = MV.parse("comparison__closest", "What is the nearest to -1/2 in -12, -4, 5, -2?")
    assert p.answer == "-2" and p.candidates["second_closest"] == ["-4"]
    r = MV.parse("numbers__round_number", "Round -14.05 to one dp.")
    assert r.answer == "-14.1" and r.variables["round_up"] and r.candidates["wrong_direction"] == ["-14"]
    t = MV.parse("numbers__round_number", "Round 519340 to the nearest 10000.")
    assert t.answer == "520000" and t.variables["exponent"] == 4 and t.variables["deciding_digit"] == 9
    d = MV.parse("numbers__round_number", "What is -0.6995 rounded to two decimal places?")
    assert d.answer == "-0.7" and d.variables["deciding_digit"] == 9


def test_division_family():
    p = MV.parse("arithmetic__div", "Calculate -2946 divided by -4.")
    assert p.answer == "1473/2" and p.candidates["unreduced"] == ["2946/4"] and p.variables["gcd"] == 2
    r = MV.parse("numbers__div_remainder", "What is the remainder when 539 is divided by 73?")
    assert r.answer == "28" and r.variables["quotient"] == 7 and r.variables["partial_remainders"] == [5, 53, 28]
    g = MV.parse("numbers__gcd", "What is the highest common divisor of 260 and 234?")
    assert g.answer == "26" and g.variables["euclid_remainders"] == [26, 0] and not g.variables["smaller_divides"]


def test_add_or_sub_columns():
    p = MV.parse("arithmetic__add_or_sub", "What is -0.79 minus 3.667?")
    assert p.answer == "-4.457" and p.variables["effective_add"]
    assert p.variables["carries"][:3] == [0, 1, 1] and p.variables["result_digits"][:4] == [7, 5, 4, 4]
    assert MV.parse("arithmetic__add_or_sub", "What is the difference between 4 and 0.906?").answer == "3.094"
    assert MV.parse("arithmetic__add_or_sub", "What is 3 less than 10?").answer == "7"
    q = MV.parse("arithmetic__add_or_sub", "-123.642 - 0.1")
    assert q.answer == "-123.742" and q.variables["effective_add"] and "-123.642" in q.candidates["echo"]
    s = MV.parse("arithmetic__add_or_sub", "What is 0.5 - 20464?")
    assert s.answer == "-20463.5" and not s.variables["effective_add"] and s.variables["bigger_operand"] == "b"


def test_add_sub_multiple_competing_intermediates():
    p = MV.parse("arithmetic__add_sub_multiple", "Evaluate 1 - -2 - ((-1 - -1) + -1).")
    assert p.answer == "4"
    assert p.variables["subexpression_values"] == [3, 0, -1, 4]  # post-order tree reduction
    assert p.variables["prefix_subtotals"] == [1, 3, 4]  # top-level chain, the parenthesized term evaluated whole
    assert p.variables["reading_subtotals"] == [1, 3, 4, 3, 4]  # signed leaves in reading order
    assert MV.parse("arithmetic__add_sub_multiple", "8 - (5 - 3) - 0").variables["prefix_subtotals"] == [8, 6, 6]


def test_linear_equations():
    p = MV.parse("algebra__linear_1d", "Solve 0 = 59*u - 33 + 564 for u.")
    assert p.answer == "-9" and p.variables["coefficient"] == "-59" and p.variables["constant"] == "531"
    q = MV.parse("algebra__linear_1d", "Solve 5*v + 2*v - 35 = 0 for v.")
    assert q.answer == "5"
    r = MV.parse("algebra__linear_2d", "Solve 3*s - 1 = 5*n - 9*n, 0 = -3*n - s + 2 for n.")
    assert r.answer == "1" and r.variables["other_solution"] == "-1"
    with pytest.raises(MV.Unparsed):
        MV.parse("algebra__linear_1d", "Solve 2*x = 3*y for x.")


@pytest.mark.skipif(not CORPUS.exists(), reason="the BPE corpus is not on this machine")
def test_every_dev_row_parses_to_its_gold_answer():
    pd = pytest.importorskip("pandas")
    frame = pd.read_parquet(CORPUS, columns=["module", "split", "question", "answer"])
    frame = frame[(frame.split == "dev") & frame.module.isin(MV.PARSERS)]
    assert set(frame.module) == set(MV.PARSERS)
    for module, question, answer in zip(frame.module, frame.question, frame.answer):
        assert MV.parse(module, question).answer == answer, question


def test_capture_columns_name_the_prompt_layout():
    width, slots = 40, 8
    cols = column_index(width, slots)
    names = column_names(slots)
    assert len(cols) == len(names)
    think = think_columns(width, slots)
    assert cols[names.index("think")] == think.start - 1
    assert [cols[names.index(f"slot{s}")] for s in range(slots)] == list(range(think.start, think.stop))
    assert cols[names.index("answer_token")] == width - 1 and cols[names.index("ans0")] == width


def test_key_regions_cover_each_row_once():
    width, total, slots = 40, 50, 8
    regions = key_regions(np.array([35, 40]), width, total, slots)
    pad = len(REGIONS)
    assert (regions[0, :5] == pad).all() and regions[0, 5] == 0 and regions[1, 0] == 0
    think = think_columns(width, slots)
    assert (regions[:, think.start - 1] == REGIONS.index("think")).all()
    assert (regions[:, think][0] == np.arange(3, 3 + slots)).all()
    assert (regions[:, width - 2] == REGIONS.index("end_think")).all()
    assert (regions[:, width:] == REGIONS.index("answer_latents")).all()
    assert (regions[1] == REGIONS.index("question")).sum() == think.start - 2  # columns 1 .. think.start - 2


def test_bench_prefix_and_extras():
    modules = ["a"] * 600 + ["b"] * 600
    bench, extra = bench_and_extra(modules, 256, ("b",))
    assert len(bench) == 2 * BENCH_PER_MODULE and (bench[:BENCH_PER_MODULE] == np.arange(BENCH_PER_MODULE)).all()
    assert (extra == 600 + BENCH_PER_MODULE + np.arange(256)).all()
    with pytest.raises(SystemExit):
        bench_and_extra(["a"] * 300, 256, ("a",))
