"""Exact counterfactual answers for C1's interchange interventions
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §4, §5.3 C1). CPU only.

An interchange of variable V from a donor into a recipient asks: if the
recipient's computation used the donor's value of V and its own value of every
other variable, what would it answer? ``INTERCHANGES[module][V]`` computes that
answer exactly from the two parsed problems, or None where it is undefined
(for example a place the recipient's number does not have).

A swap's outcome is classified against every interchange of the module at
once, plus "unchanged" (the recipient's own answer) and "donor" (the donor's
answer, except where an interchange's answer is the donor's by definition).
That is what lets one swap separate competing algorithms: the
subspace read as "place" may in fact carry "left_index", and then the answer
lands on the left_index prediction instead. ``eligible`` admits a pair only
when the swapped variable differs, its own prediction is defined, and every
defined category is a distinct answer, so no outcome falls in two categories.
A ``same_value`` donor holds the swapped variable equal while the recipient's
answer and the donor's differ (for a variable that is the answer, such as the
place-value digit, the rest of the question differs instead): the
specificity control, under which the answer must stay unchanged.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

import numpy as np

from . import mech_variables as MV


def _place_digit(p: MV.Problem, k: int) -> str | None:
    n = p.variables["number"]
    return n[len(n) - 1 - k] if 0 <= k < len(n) else None


def _left_digit(p: MV.Problem, i: int) -> str | None:
    n = p.variables["number"]
    return n[i] if 0 <= i < len(n) else None


PLACE_VALUE = {
    # PV-ptr (from the right): the recipient's digit at the donor's place.
    "place": lambda r, d: _place_digit(r, d.variables["place"]),
    # PV-ptr (from the left): the recipient's digit at the donor's left index.
    "left_index": lambda r, d: _left_digit(r, d.variables["left_index"]),
    # PV-val: the donor's digit.
    "digit": lambda r, d: str(d.variables["digit"]),
    # PV-len: the recipient's place re-derived against the donor's length.
    "length": lambda r, d: _left_digit(r, d.variables["length"] - 1 - r.variables["place"]),
}


def _sorted_items(items: list[str], descending: bool) -> list[str]:
    return sorted(items, key=Fraction, reverse=descending)


def _sort_first(r: MV.Problem, d: MV.Problem) -> str | None:
    """SORT-elim: the donor's first-emitted index, then elimination of the rest."""
    i = d.variables["order"][0]
    items = r.variables["items"]
    if i >= len(items):
        return None
    rest = items[:i] + items[i + 1:]
    return ", ".join([items[i], *_sorted_items(rest, r.variables["descending"])])


def _sort_permutation(r: MV.Problem, d: MV.Problem) -> str | None:
    """SORT-rank: the recipient's elements in the donor's whole order."""
    if d.variables["n"] != r.variables["n"]:
        return None
    return ", ".join(r.variables["items"][i] for i in d.variables["order"])


SORT = {
    # SORT-dir: the recipient's list in the donor's direction.
    "descending": lambda r, d: ", ".join(_sorted_items(r.variables["items"], d.variables["descending"])),
    "first_index": _sort_first,
    "order": _sort_permutation,
}


def _div_negative(r: MV.Problem, d: MV.Problem) -> str | None:
    value = Fraction(r.variables["a"], r.variables["b"])
    return MV.fmt(abs(value) if not d.variables["negative"] else -abs(value)) if value else None


def _add_negative(r: MV.Problem, d: MV.Problem) -> str | None:
    result = Decimal(r.answer)
    return MV.fmt_decimal(abs(result) if not d.variables["negative"] else -abs(result)) if result else None


def round_at(value: str, exponent: int, up: bool | None = None) -> str:
    """``value`` rounded half away from zero at 10^exponent, or with the
    round-up bit forced to ``up``."""
    x = Decimal(value)
    q = Decimal(1).scaleb(exponent)
    with localcontext() as ctx:
        ctx.prec = 60
        if up is None:
            return MV.fmt_decimal((x / q).to_integral_value(rounding=ROUND_HALF_UP) * q)
        truncated = (x / q).to_integral_value(rounding="ROUND_DOWN") * q
        return MV.fmt_decimal(truncated + (q if x >= 0 else -q) if up else truncated)


ROUND = {
    # RND-bit: the recipient truncated at its own place, with the donor's round-up bit.
    "round_up": lambda r, d: round_at(r.variables["value"], r.variables["exponent"], d.variables["round_up"]),
    # RND-place: the recipient rounded at the donor's place.
    "exponent": lambda r, d: round_at(r.variables["value"], d.variables["exponent"]),
}

INTERCHANGES = {
    "numbers__place_value": PLACE_VALUE,
    "comparison__sort": SORT,
    "arithmetic__div": {"negative": _div_negative},
    "arithmetic__add_or_sub": {"negative": _add_negative},
    "numbers__round_number": ROUND,
}


# Interchange variables that are not a parsed variable of the same name.
DERIVED = {"first_index": lambda p: p.variables["order"][0]}
# Variables whose value is the answer: a same-value donor then has the same
# answer, and differs only in the rest of the question.
ANSWER_VALUED = {("numbers__place_value", "digit")}


def value(p: MV.Problem, variable: str):
    v = DERIVED[variable](p) if variable in DERIVED else p.variables[variable]
    return tuple(v) if isinstance(v, list) else v


# Modules where one interchange's answer is the donor's answer by definition
# (PV-val): "donor" is then that category, not a separate one.
DONOR_IS = {"numbers__place_value": "cf_digit"}


def predictions(r: MV.Problem, d: MV.Problem) -> dict[str, str | None]:
    """Every category's answer for donor d swapped into recipient r."""
    out = {f"cf_{name}": fn(r, d) for name, fn in INTERCHANGES[r.module].items()}
    out["unchanged"] = r.answer
    if r.module not in DONOR_IS:
        out["donor"] = d.answer
    return out


def eligible(r: MV.Problem, d: MV.Problem, variable: str) -> bool:
    if r.module != d.module or value(r, variable) == value(d, variable):
        return False
    preds = predictions(r, d)
    if preds[f"cf_{variable}"] is None:
        return False
    defined = [a for a in preds.values() if a is not None]
    return len(set(defined)) == len(defined)


def same_value(r: MV.Problem, d: MV.Problem, variable: str) -> bool:
    if r.module != d.module or value(r, variable) != value(d, variable):
        return False
    if (r.module, variable) in ANSWER_VALUED:
        return r.variables != d.variables
    return r.answer != d.answer


def pair(recipients: list[MV.Problem], donors: list[MV.Problem], variable: str, rng: np.random.Generator,
         rule=eligible, exclude_self: bool = True) -> np.ndarray:
    """One donor index per recipient (-1: none qualifies), uniform among those
    ``rule`` admits: the first admitted donor of a fresh random permutation.
    ``exclude_self``: recipients and donors are one list, and a row is never
    its own donor."""
    out = np.full(len(recipients), -1)
    for i, r in enumerate(recipients):
        for j in rng.permutation(len(donors)):
            if not (exclude_self and j == i) and rule(r, donors[j], variable):
                out[i] = j
                break
    return out


def classify(answer: str | None, preds: dict[str, str | None], same) -> dict[str, bool]:
    """Which categories ``answer`` lands in (``same(a, b)``: the grader's
    answer equivalence)."""
    return {k: answer is not None and v is not None and bool(same(answer, v)) for k, v in preds.items()}
