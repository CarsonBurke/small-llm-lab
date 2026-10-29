"""``mech_behaviour``: answer classes and the swapped-answer chance rate (CPU)."""

from __future__ import annotations

import numpy as np

from postraining.latent_jepa import mech_behaviour as B
from postraining.latent_jepa import mech_variables as MV


def test_classes():
    p = MV.parse("numbers__place_value", "What is the tens digit of 81632?")
    assert B.classify(p, "3") == "correct" and B.classify(p, "6") == "off_by_one"
    assert B.classify(p, "8") == "other_place" and B.classify(p, None) == "unparsed"
    s = MV.parse("comparison__sort", "Sort 3, -1, 7 in ascending order.")
    assert B.classify(s, "7, 3, -1") == "opposite_direction"
    assert B.classify(s, "-1, 3, 3") == "duplicate"
    assert B.classify(s, "-1, 3") == "wrong_length"
    assert B.classify(s, "3, -1, 7") == "wrong_order"
    assert B.classify(s, "-1, 3, 8") == "foreign_element"


def test_chance_uses_other_prompts_answers():
    ps = [MV.parse("numbers__place_value", q) for q in
          ("What is the tens digit of 81632?", "What is the units digit of 4705?", "What is the units digit of 999?")]
    answers = ["6", "0", "1"]  # off-by-one for the first two, other for the third
    out = {r["class"]: r for r in B.tally(ps, answers, [0, 1, 2], np.random.default_rng(0))}
    assert out["off_by_one"]["count"] == 2 and out["off_by_one"]["wrong"] == 3
    assert 0 <= out["off_by_one"]["chance_rate"] < 1
