"""``mech_counterfactual``: exact interchange answers and pair eligibility (CPU)."""

from __future__ import annotations

import numpy as np

from postraining.latent_jepa import mech_counterfactual as CF
from postraining.latent_jepa import mech_variables as MV


def pv(q):
    return MV.parse("numbers__place_value", q)


def test_place_value_interchanges_are_exact():
    r = pv("What is the tens digit of 81632?")  # place 1, left index 3, digit 3, length 5
    d = pv("What is the hundreds digit of 4705?")  # place 2, left index 1, digit 7, length 4
    p = CF.predictions(r, d)
    assert p["cf_place"] == "6"  # recipient's hundreds digit
    assert p["cf_left_index"] == "1"  # recipient's digit at left index 1
    assert p["cf_digit"] == "7"
    assert p["cf_length"] == "6"  # left index 4 - 1 - 1 = 2 of 81632
    assert p["unchanged"] == "3" and "donor" not in p  # the donor's answer is cf_digit here
    assert not CF.eligible(r, d, "place")  # cf_place == cf_length: not a separating pair
    d2 = pv("What is the thousands digit of 905218?")  # place 3, left 2, digit 5, length 6
    p2 = CF.predictions(r, d2)
    assert (p2["cf_place"], p2["cf_left_index"], p2["cf_digit"], p2["cf_length"]) == ("1", "6", "5", "2")
    assert CF.eligible(r, d2, "place") and CF.eligible(r, d2, "digit")


def test_eligible_requires_distinct_categories():
    r = pv("What is the units digit of 9024617?")  # place 0, left 6, digit 7, length 7
    d = pv("What is the thousands digit of 38152?")  # place 3, left 1, digit 8, length 5
    p = CF.predictions(r, d)
    assert p == {"cf_place": "4", "cf_left_index": "0", "cf_digit": "8", "cf_length": "6", "unchanged": "7"}
    assert CF.eligible(r, d, "place")
    e = pv("What is the tens digit of 52114?")  # cf_digit 1 == cf_place (the recipient's tens digit)
    assert not CF.eligible(r, e, "place")


def test_undefined_prediction_is_ineligible():
    r = pv("What is the tens digit of 52?")
    d = pv("What is the ten thousands digit of 123456?")
    assert CF.predictions(r, d)["cf_place"] is None
    assert not CF.eligible(r, d, "place")


def test_sort_interchanges():
    r = MV.parse("comparison__sort", "Sort 3, -1, 7 in ascending order.")
    d = MV.parse("comparison__sort", "Sort 5, 2, 9 in descending order.")
    p = CF.predictions(r, d)
    assert p["cf_descending"] == "7, 3, -1"
    assert p["cf_first_index"] == "7, -1, 3"  # donor emits its index 2 first, the rest ascending
    assert p["cf_order"] == "7, 3, -1"  # donor order (2, 0, 1)


def test_signs_and_rounding():
    r = MV.parse("arithmetic__div", "Divide -12 by 4.")
    d = MV.parse("arithmetic__div", "Divide 6 by 4.")
    assert CF.predictions(r, d)["cf_negative"] == "3"
    a = MV.parse("arithmetic__add_or_sub", "What is 2.5 - 7?")
    b = MV.parse("arithmetic__add_or_sub", "What is 1 + 2?")
    assert CF.predictions(a, b)["cf_negative"] == "4.5"
    assert CF.round_at("3.14159", -2) == "3.14"
    assert CF.round_at("3.14159", -2, up=True) == "3.15"
    assert CF.round_at("-2.5", 0) == "-3"
    assert CF.round_at("-2.5", 0, up=False) == "-2"
    x = MV.parse("numbers__round_number", "Round 3.14159 to two decimal places.")
    y = MV.parse("numbers__round_number", "Round 0.987 to the nearest integer.")
    p = CF.predictions(x, y)
    assert p["cf_round_up"] == "3.15" and p["cf_exponent"] == "3"


def test_pairing_is_deterministic_and_respects_the_rule():
    qs = [f"What is the {p} digit of {n}?" for p in ("units", "tens", "hundreds", "thousands")
          for n in ("905218", "81632", "4705", "3916284")]
    ps = [pv(q) for q in qs]
    a = CF.pair(ps, ps, "place", np.random.default_rng(0))
    b = CF.pair(ps, ps, "place", np.random.default_rng(0))
    assert (a == b).all()
    for i, j in enumerate(a):
        if j >= 0:
            assert j != i and CF.eligible(ps[i], ps[j], "place")
    s = CF.pair(ps, ps, "place", np.random.default_rng(0), rule=CF.same_value)
    for i, j in enumerate(s):
        if j >= 0:
            assert ps[i].variables["place"] == ps[j].variables["place"] and ps[i].answer != ps[j].answer


def test_same_value_donors():
    r = pv("What is the tens digit of 81632?")
    assert CF.same_value(r, pv("What is the units digit of 4703?"), "digit")  # digit 3 twice
    assert not CF.same_value(r, pv("What is the units digit of 4705?"), "digit")
    assert CF.same_value(r, pv("What is the tens digit of 4795?"), "place")
    assert not CF.same_value(r, pv("What is the tens digit of 4735?"), "place")  # same answer
    a = MV.parse("comparison__sort", "Sort 3, -1, 7 in ascending order.")
    b = MV.parse("comparison__sort", "Sort 4, 1, 2.")
    assert CF.value(a, "first_index") == 1 and CF.same_value(a, b, "first_index")
