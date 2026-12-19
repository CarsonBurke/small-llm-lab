"""Exact intermediate variables of DeepMind Mathematics questions, for the
thought-mechanism study (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md).

``parse(module, question)`` returns a ``Problem``. It holds the question's
template (numbers and option letters masked), the exact variables of the
competing algorithms for its family (§4 of the plan), the answer recomputed
from them, and candidate answers by role. The roles are the target, frontier
intermediates, and distractors such as operand echoes, off-by-one positions,
or the opposite direction. Arithmetic is exact (``Fraction``, and ``Decimal``
for decimal operands), so the recomputed answer must equal the dataset's gold
string. ``tests/test_latent_jepa_mech_variables.py`` checks that over the dev
split, and the analyses use only rows where it holds.

A question this module cannot parse raises ``Unparsed``. Analyses count those
rows rather than guessing.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

SCHEMA = "latent_jepa_mech_variables/v1"
NUMBER = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_NUMBER = re.compile(NUMBER)
ORDINALS = {"": 1, "second ": 2, "third ": 3, "fourth ": 4, "fifth ": 5, "sixth ": 6, "seventh ": 7, "eighth ": 8}
PLACES = {"units": 0, "tens": 1, "hundreds": 2, "thousands": 3, "ten thousands": 4, "hundred thousands": 5,
          "millions": 6, "ten millions": 7, "hundred millions": 8}
WORD_DIGITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
               "nine": 9}
NEAREST = {"integer": 0, "ten": 1, "one hundred": 2, "one thousand": 3, "ten thousand": 4,
           "one hundred thousand": 5, "one million": 6, "ten million": 7}


class Unparsed(ValueError):
    pass


@dataclass
class Problem:
    module: str
    template: str
    variables: dict
    answer: str  # recomputed from the variables, in the dataset's format
    # role -> candidate answer strings (target first under "target")
    candidates: dict[str, list[str]] = field(default_factory=dict)


def template_of(question: str) -> str:
    """The question with numbers -> N and option letters -> (v)."""
    return _NUMBER.sub("N", re.sub(r"\([a-z]\)", "(v)", question))


def number(text: str) -> Fraction:
    return Fraction(text)


def fmt(x: Fraction) -> str:
    """DeepMind's rational format: an integer, or p/q in lowest terms."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def fmt_decimal(x: Decimal) -> str:
    """A Decimal without exponent or trailing zeros (``-0`` as ``0``)."""
    if x == 0:
        return "0"
    s = format(x.normalize(), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def operands(question: str) -> list[str]:
    """Every number literal of the question, in order (the echo distractors)."""
    return _NUMBER.findall(question)


def _echoes(question: str, *exclude: str) -> list[str]:
    seen = []
    for x in operands(question):
        for v in (x, x.lstrip("-")):
            if v not in seen and v not in exclude:
                seen.append(v)
    return seen


# -- numbers ---------------------------------------------------------------

def place_value(question: str) -> Problem:
    m = re.fullmatch(r"What is the (.+) digit of (\d+)\?", question)
    if not m or m.group(1) not in PLACES:
        raise Unparsed(question)
    k, n = PLACES[m.group(1)], m.group(2)
    length = len(n)
    if k >= length:
        raise Unparsed(question)
    left = length - 1 - k
    digit = n[left]
    off = {f"place{j}": n[length - 1 - j] for j in range(length) if j != k}
    return Problem("numbers__place_value", template_of(question),
                   {"place": k, "length": length, "left_index": left, "digit": int(digit), "number": n,
                    "digits_from_right": [int(c) for c in reversed(n)]},
                   digit, {"target": [digit], "off_by_one": sorted({off[f"place{j}"] for j in (k - 1, k + 1)
                                                                     if f"place{j}" in off} - {digit}),
                           "other_place": sorted(set(off.values()) - {digit})})


def round_number(question: str) -> Problem:
    m = re.fullmatch(r"(?:Round (\S+) to|What is (\S+) rounded to) (.+?)[.?]", question)
    if not m:
        raise Unparsed(question)
    x = Decimal(m.group(1) or m.group(2))
    spec = m.group(3)
    if d := re.fullmatch(r"(\w+) (?:decimal places?|dps?)", spec):
        word = d.group(1)
        places = WORD_DIGITS[word] if word in WORD_DIGITS else int(word)
        exponent = -places
    elif d := re.fullmatch(r"the nearest (.+)", spec):
        unit = d.group(1)
        if unit in NEAREST:
            exponent = NEAREST[unit]
        elif re.fullmatch(r"10*", unit) and unit.startswith("1"):
            exponent = len(unit) - 1
        else:
            raise Unparsed(question)
    else:
        raise Unparsed(question)
    q = Decimal(1).scaleb(exponent)
    with localcontext() as ctx:
        ctx.prec = 60
        truncated = (x / q).to_integral_value(rounding="ROUND_DOWN") * q
        rounded = (x / q).to_integral_value(rounding=ROUND_HALF_UP) * q
        deciding = int((abs(x) / q * 10).to_integral_value(rounding="ROUND_DOWN") % 10)
        up = abs(rounded) > abs(truncated)
        other = truncated if up else truncated + (q if x >= 0 else -q)
    return Problem("numbers__round_number", template_of(question),
                   {"exponent": exponent, "deciding_digit": deciding, "round_up": bool(up),
                    "sign": -1 if x < 0 else 1, "value": str(x)},
                   fmt_decimal(rounded),
                   {"target": [fmt_decimal(rounded)], "wrong_direction": [fmt_decimal(other)],
                    "echo": _echoes(question, fmt_decimal(rounded))})


def div_remainder(question: str) -> Problem:
    m = re.fullmatch(r"(?:What is|Calculate) the remainder when (\d+) is divided by (\d+)[.?]", question)
    if not m:
        raise Unparsed(question)
    a, b = int(m.group(1)), int(m.group(2))
    q, r = divmod(a, b)
    partial, run = [], 0
    for c in str(a):
        run = (run * 10 + int(c)) % b
        partial.append(run)
    return Problem("numbers__div_remainder", template_of(question),
                   {"dividend": a, "divisor": b, "quotient": q, "product": q * b, "remainder": r,
                    "partial_remainders": partial},
                   str(r), {"target": [str(r)], "quotient": [str(q)], "frontier": [str(p) for p in partial[:-1]],
                            "echo": _echoes(question, str(r)), "off_by_one": [str(r - 1), str(r + 1)]})


def gcd_problem(question: str) -> Problem:
    m = re.fullmatch(r"(?:What is|Calculate) the (?:greatest|highest) common (?:divisor|factor) of (\d+) and (\d+)[.?]",
                     question)
    if not m:
        raise Unparsed(question)
    a, b = int(m.group(1)), int(m.group(2))
    chain, x, y = [], max(a, b), min(a, b)
    while y:
        x, y = y, x % y
        chain.append(y)
    g = math.gcd(a, b)
    small = min(a, b)
    return Problem("numbers__gcd", template_of(question),
                   {"a": a, "b": b, "gcd": g, "smaller": small, "smaller_divides": max(a, b) % small == 0,
                    "euclid_remainders": chain},
                   str(g), {"target": [str(g)], "smaller": [str(small)] if small != g else [],
                            "frontier": [str(c) for c in chain if c not in (0, g)], "echo": _echoes(question, str(g))})


# -- comparison ------------------------------------------------------------

def _values(text: str) -> list[str]:
    items = [t.strip() for t in text.split(",")]
    if not all(re.fullmatch(NUMBER, t) for t in items):
        raise Unparsed(text)
    return items


def _options(text: str) -> tuple[list[str], list[str]]:
    found = re.findall(r"\(([a-z])\) (" + NUMBER + r")", text)
    if not found or "".join(f[0] for f in found) != "abcdefgh"[:len(found)]:
        raise Unparsed(text)
    return [f[0] for f in found], [f[1] for f in found]


def _ranks(values: list[Fraction]) -> list[int]:
    """0-based ascending rank of each element (the elements are distinct)."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0] * len(values)
    for r, i in enumerate(order):
        ranks[i] = r
    return ranks


def sort_problem(question: str) -> Problem:
    m = re.fullmatch(r"(Sort|Put) (.+?)(?: in (ascending|increasing|descending|decreasing) order)?\.", question)
    if not m:
        raise Unparsed(question)
    items = _values(m.group(2))
    values = [number(t) for t in items]
    if len(set(values)) != len(values):
        raise Unparsed(question)
    descending = m.group(3) in ("descending", "decreasing")
    order = sorted(range(len(items)), key=values.__getitem__, reverse=descending)
    answer = ", ".join(items[i] for i in order)
    reverse = ", ".join(items[i] for i in reversed(order))
    return Problem("comparison__sort", template_of(question),
                   {"descending": descending, "explicit_direction": m.group(3) is not None, "verb": m.group(1),
                    "n": len(items), "items": items, "ranks": _ranks(values), "order": order},
                   answer, {"target": [answer], "opposite_direction": [reverse],
                            # the first element of the target, and each element as a first emission
                            "first": [items[order[0]]], "elements": items})


def kth_problem(question: str) -> Problem:
    m = re.fullmatch(r"What is the (\w+ )?(biggest|smallest) value in (.+)\?", question)
    lettered = False
    if m:
        items, letters = _values(m.group(3)), None
    else:
        m = re.fullmatch(r"Which is the (\w+ )?(biggest|smallest) value\?\s+(.+)", question)
        if not m:
            raise Unparsed(question)
        letters, items = _options(m.group(3))
        lettered = True
    ordinal = m.group(1) or ""
    if ordinal not in ORDINALS:
        raise Unparsed(question)
    k, biggest = ORDINALS[ordinal], m.group(2) == "biggest"
    values = [number(t) for t in items]
    if len(set(values)) != len(values) or k > len(items):
        raise Unparsed(question)
    order = sorted(range(len(items)), key=values.__getitem__, reverse=biggest)
    say = (lambda i: letters[i]) if lettered else (lambda i: items[i])
    answer = say(order[k - 1])
    return Problem("comparison__kth_biggest", template_of(question),
                   {"k": k, "biggest": biggest, "lettered": lettered, "n": len(items), "items": items,
                    "ranks": _ranks(values), "answer_index": order[k - 1], "order": order},
                   answer, {"target": [answer], "extreme": [say(order[0])] if k > 1 else [],
                            "off_by_one": [say(order[j]) for j in (k - 2, k) if 0 <= j < len(items)],
                            "opposite_direction": [say(order[len(items) - k])] if len(items) - k != k - 1 else [],
                            "elements": [say(i) for i in range(len(items))]})


def closest_problem(question: str) -> Problem:
    m = re.fullmatch(r"What is the (?:closest|nearest) to (" + NUMBER + r") in (.+)\?", question)
    lettered = False
    if m:
        items, letters = _values(m.group(2)), None
    else:
        m = re.fullmatch(r"Which is the (?:closest|nearest) to (" + NUMBER + r")\?\s+(.+)", question)
        if not m:
            raise Unparsed(question)
        letters, items = _options(m.group(2))
        lettered = True
    t = number(m.group(1))
    values = [number(x) for x in items]
    distance = [abs(v - t) for v in values]
    order = sorted(range(len(items)), key=distance.__getitem__)
    if len(items) > 1 and distance[order[0]] == distance[order[1]]:
        raise Unparsed(question)
    say = (lambda i: letters[i]) if lettered else (lambda i: items[i])
    answer = say(order[0])
    return Problem("comparison__closest", template_of(question),
                   {"target_value": m.group(1), "lettered": lettered, "n": len(items), "items": items,
                    "answer_index": order[0], "distance_ranks": _ranks(distance),
                    "below_target": [v < t for v in values]},
                   answer, {"target": [answer], "second_closest": [say(order[1])],
                            "elements": [say(i) for i in range(len(items))]})


PAIR_IS = [  # (pattern, relation)
    (r"Is (\S+) (?:greater|bigger) than (\S+)\?", ">"), (r"Is (\S+) > (\S+)\?", ">"),
    (r"Is (\S+) (?:smaller|less) than (\S+)\?", "<"), (r"Is (\S+) < (\S+)\?", "<"),
    (r"Is (\S+) (?:at least as big as|greater than or equal to|at least) (\S+)\?", ">="),
    (r"Is (\S+) >= (\S+)\?", ">="),
    (r"Is (\S+) (?:at most as big as|less than or equal to|at most) (\S+)\?", "<="), (r"Is (\S+) <= (\S+)\?", "<="),
    (r"Is (\S+) equal to (\S+)\?", "=="), (r"Does (\S+) = (\S+)\?", "=="),
    (r"Do (\S+) and (\S+) have the same value\?", "=="), (r"Are (\S+) and (\S+) equal\?", "=="),
    (r"Is (\S+) not equal to (\S+)\?", "!="), (r"Is (\S+) != (\S+)\?", "!="),
    (r"Are (\S+) and (\S+) (?:unequal|nonequal|non-equal)\?", "!="),
    (r"Do (\S+) and (\S+) have different values\?", "!="),
]
RELATIONS = {">": lambda c: c > 0, "<": lambda c: c < 0, ">=": lambda c: c >= 0, "<=": lambda c: c <= 0,
             "==": lambda c: c == 0, "!=": lambda c: c != 0}


def pair_problem(question: str) -> Problem:
    m = re.fullmatch(r"Which is (smaller|bigger|greater): (\S+) or (\S+)\?", question)
    if m:
        a, b, relation = m.group(2), m.group(3), "which_smaller" if m.group(1) == "smaller" else "which_bigger"
    else:
        for pattern, relation in PAIR_IS:
            if m := re.fullmatch(pattern, question):
                a, b = m.group(1), m.group(2)
                break
        else:
            raise Unparsed(question)
    if not (re.fullmatch(NUMBER, a) and re.fullmatch(NUMBER, b)):
        raise Unparsed(question)
    cmp = (number(a) > number(b)) - (number(a) < number(b))
    if relation.startswith("which"):
        if cmp == 0:
            raise Unparsed(question)
        answer = a if (cmp > 0) == (relation == "which_bigger") else b
        other = b if answer == a else a
        return Problem("comparison__pair", template_of(question),
                       {"relation": relation, "cmp": cmp, "a": a, "b": b, "answer_first": answer == a},
                       answer, {"target": [answer], "opposite": [other]})
    answer = str(RELATIONS[relation](cmp))
    return Problem("comparison__pair", template_of(question), {"relation": relation, "cmp": cmp, "a": a, "b": b},
                   answer, {"target": [answer], "opposite": [str(answer == "False")]})


# -- arithmetic ------------------------------------------------------------

def div_problem(question: str) -> Problem:
    m = re.fullmatch(r"(?:Divide (\S+) by (\S+)\.|(?:Calculate |What is )?(\S+) divided by (\S+?)[.?]?)", question)
    if not m:
        raise Unparsed(question)
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    if not (re.fullmatch(r"-?\d+", a) and re.fullmatch(r"-?\d+", b)) or int(b) == 0:
        raise Unparsed(question)
    p, q = int(a), int(b)
    value = Fraction(p, q)
    g = math.gcd(p, q)
    unreduced = f"{'-' if (p < 0) != (q < 0) else ''}{abs(p)}/{abs(q)}"
    return Problem("arithmetic__div", template_of(question),
                   {"a": p, "b": q, "negative": value < 0, "divisible": p % q == 0, "gcd": g,
                    "reduced_numerator": value.numerator, "reduced_denominator": value.denominator},
                   fmt(value), {"target": [fmt(value)], "unreduced": [unreduced] if unreduced != fmt(value) else [],
                                "sign_flip": [fmt(-value)] if value else [], "echo": _echoes(question, fmt(value))})


ADD_OR_SUB = [  # (pattern, op) with op(a, b)
    (r"(?:What is |Calculate |Work out )?(\S+) - (\S+?)[.?]?", lambda a, b: a - b),
    (r"What is (\S+) minus (\S+)\?", lambda a, b: a - b),
    (r"What is (\S+) take away (\S+)\?", lambda a, b: a - b),
    (r"What is (\S+) less than (\S+)\?", lambda a, b: b - a),
    (r"Subtract (\S+) from (\S+)\.", lambda a, b: b - a),
    (r"What is the difference between (\S+) and (\S+)\?", lambda a, b: abs(a - b)),
    (r"What is the distance between (\S+) and (\S+)\?", lambda a, b: abs(a - b)),
    (r"(?:What is |Calculate |Work out )?(\S+?) ?\+ ?(\S+?)[.?]?", lambda a, b: a + b),
    (r"What is (\S+) plus (\S+)\?", lambda a, b: a + b),
    (r"(?:Add together|Add|Put together|Sum|Total of) (\S+) and (\S+)\.", lambda a, b: a + b),
]


def _columns(x: Decimal, lo: int, hi: int) -> list[int]:
    """|x|'s digits at powers lo..hi."""
    s = abs(x).scaleb(-lo).to_integral_value()
    return [int(s // 10 ** i % 10) for i in range(hi - lo + 1)]


def add_or_sub(question: str) -> Problem:
    for pattern, op in ADD_OR_SUB:
        if m := re.fullmatch(pattern, question):
            a, b = m.group(1), m.group(2)
            if re.fullmatch(r"-?\d+(?:\.\d+)?", a) and re.fullmatch(r"-?\d+(?:\.\d+)?", b):
                break
    else:
        raise Unparsed(question)
    x, y = Decimal(a), Decimal(b)
    result = op(x, y)
    # The magnitude operation actually performed: |x| (+ or -) |y|, column-aligned.
    effective_add = (x >= 0) == (y >= 0) if op(Decimal(1), Decimal(1)) == 2 else (x >= 0) != (y >= 0)
    lo = min(v.as_tuple().exponent for v in (x, y))
    hi = max(len(str(int(abs(v)))) for v in (x, y, result)) + 1
    big, small = (x, y) if abs(x) >= abs(y) else (y, x)
    dx, dy = _columns(big, lo, hi), _columns(small, lo, hi)
    carries, c = [], 0
    for i in range(len(dx)):
        if effective_add:
            c = (dx[i] + dy[i] + c) // 10
        else:
            c = int(dx[i] - dy[i] - c < 0)
        carries.append(c)
    answer = fmt_decimal(result)
    return Problem("arithmetic__add_or_sub", template_of(question),
                   {"a": a, "b": b, "effective_add": effective_add, "negative": result < 0,
                    "bigger_operand": "a" if abs(x) >= abs(y) else "b", "lowest_power": lo,
                    "carries": carries, "result_digits": _columns(result, lo, hi)},
                   answer, {"target": [answer], "sign_flip": [fmt_decimal(-result)] if result else [],
                            "echo": _echoes(question, answer)})


def _expression(question: str) -> str:
    m = re.fullmatch(r"(?:What is the value of |Evaluate |Calculate |What is |Work out )?(.+?)[.?]?", question)
    return m.group(1)


def add_sub_multiple(question: str) -> Problem:
    text = _expression(question)
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise Unparsed(question) from e

    def value(node) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = value(node.left), value(node.right)
            return left + right if isinstance(node.op, ast.Add) else left - right
        raise Unparsed(question)

    def internal(node) -> list[int]:
        """Every binary node's value, post-order (expression-tree reduction)."""
        if isinstance(node, ast.BinOp):
            return internal(node.left) + internal(node.right) + [value(node)]
        if isinstance(node, ast.UnaryOp):
            return internal(node.operand)
        return []

    def chain(node) -> list:
        """The top-level left-associative chain's operands with their signs."""
        if isinstance(node, ast.BinOp):
            return chain(node.left) + [(1 if isinstance(node.op, ast.Add) else -1, node.right)]
        return [(1, node)]

    def leaves(node, sign: int) -> list[int]:
        """Signed leaves in reading order, the signs distributed through parentheses."""
        if isinstance(node, ast.BinOp):
            return leaves(node.left, sign) + leaves(node.right, sign if isinstance(node.op, ast.Add) else -sign)
        return [sign * value(node)]

    total = value(tree)
    subexpressions = internal(tree)
    top = chain(tree)
    prefix = list(_running(sign * value(node) for sign, node in top))
    reading = list(_running(leaves(tree, 1)))
    return Problem("arithmetic__add_sub_multiple", template_of(question),
                   {"value": total, "subexpression_values": subexpressions, "prefix_subtotals": prefix,
                    "reading_subtotals": reading, "terms": len(reading),
                    "parenthesized": any(isinstance(n, ast.BinOp) for _, n in top)},
                   str(total), {"target": [str(total)], "tree_frontier": [str(v) for v in subexpressions[:-1]],
                                "prefix_frontier": [str(v) for v in prefix[:-1]],
                                "reading_frontier": [str(v) for v in reading[:-1]],
                                "echo": _echoes(question, str(total))})


def _running(values):
    total = 0
    for v in values:
        total += v
        yield total


# -- algebra ---------------------------------------------------------------

def _linear(text: str, question: str) -> dict:
    """{symbol or 1: Fraction coefficient} of an integer linear expression."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as e:
        raise Unparsed(question) from e

    def walk(node) -> dict:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return {1: Fraction(node.value)}
        if isinstance(node, ast.Name):
            return {node.id: Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return {k: -v for k, v in walk(node.operand).items()}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            out = dict(walk(node.left))
            sign = 1 if isinstance(node.op, ast.Add) else -1
            for k, v in walk(node.right).items():
                out[k] = out.get(k, 0) + sign * v
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left, right = walk(node.left), walk(node.right)
            if set(left) == {1}:
                return {k: left[1] * v for k, v in right.items()}
            if set(right) == {1}:
                return {k: right[1] * v for k, v in left.items()}
        raise Unparsed(question)

    return walk(tree)


def _equation(text: str, question: str) -> dict:
    """lhs - rhs as {symbol or 1: coefficient} (the equation reads lhs - rhs = 0)."""
    sides = text.split("=")
    if len(sides) != 2:
        raise Unparsed(question)
    lhs, rhs = _linear(sides[0], question), _linear(sides[1], question)
    out = dict(lhs)
    for k, v in rhs.items():
        out[k] = out.get(k, 0) - v
    return out


def linear_1d(question: str) -> Problem:
    m = re.fullmatch(r"Solve (.+) for ([a-z])\.", question)
    if not m:
        raise Unparsed(question)
    var = m.group(2)
    sides = m.group(1).split("=")
    if len(sides) != 2:
        raise Unparsed(question)
    lhs, rhs = _linear(sides[0], question), _linear(sides[1], question)
    if (set(lhs) | set(rhs)) - {1} != {var}:
        raise Unparsed(question)
    a = lhs.get(var, 0) - rhs.get(var, 0)  # collected coefficient: a x = c
    c = rhs.get(1, 0) - lhs.get(1, 0)  # collected constant
    if a == 0:
        raise Unparsed(question)
    x = c / a
    return Problem("algebra__linear_1d", template_of(question),
                   {"variable": var, "coefficient": fmt(a), "constant": fmt(c), "solution": fmt(x),
                    "lhs_coefficient": fmt(lhs.get(var, 0)), "rhs_coefficient": fmt(rhs.get(var, 0)),
                    "lhs_constant": fmt(lhs.get(1, 0)), "rhs_constant": fmt(rhs.get(1, 0))},
                   fmt(x), {"target": [fmt(x)], "sign_flip": [fmt(-x)] if x else [],
                            "frontier": sorted({fmt(a), fmt(c)} - {fmt(x)}), "echo": _echoes(question, fmt(x))})


def linear_2d(question: str) -> Problem:
    m = re.fullmatch(r"Solve (.+), (.+) for ([a-z])\.", question)
    if not m:
        raise Unparsed(question)
    target = m.group(3)
    e1, e2 = _equation(m.group(1), question), _equation(m.group(2), question)
    symbols = sorted((set(e1) | set(e2)) - {1})
    if len(symbols) != 2 or target not in symbols:
        raise Unparsed(question)
    other = symbols[0] if symbols[1] == target else symbols[1]
    # e: a_t t + a_o o + k = 0  ->  a_t t + a_o o = -k
    a1, b1, c1 = e1.get(target, 0), e1.get(other, 0), -e1.get(1, 0)
    a2, b2, c2 = e2.get(target, 0), e2.get(other, 0), -e2.get(1, 0)
    det = a1 * b2 - a2 * b1
    if det == 0:
        raise Unparsed(question)
    t = (c1 * b2 - c2 * b1) / det
    o = (a1 * c2 - a2 * c1) / det
    return Problem("algebra__linear_2d", template_of(question),
                   {"variable": target, "other": other, "coefficients": [fmt(v) for v in (a1, b1, c1, a2, b2, c2)],
                    "determinant": fmt(det), "eliminated_numerator": fmt(c1 * b2 - c2 * b1), "solution": fmt(t),
                    "other_solution": fmt(o)},
                   fmt(t), {"target": [fmt(t)], "other_variable": [fmt(o)] if o != t else [],
                            "sign_flip": [fmt(-t)] if t else [], "echo": _echoes(question, fmt(t))})


PARSERS = {
    "numbers__place_value": place_value,
    "numbers__round_number": round_number,
    "numbers__div_remainder": div_remainder,
    "numbers__gcd": gcd_problem,
    "comparison__sort": sort_problem,
    "comparison__kth_biggest": kth_problem,
    "comparison__closest": closest_problem,
    "comparison__pair": pair_problem,
    "arithmetic__div": div_problem,
    "arithmetic__add_or_sub": add_or_sub,
    "arithmetic__add_sub_multiple": add_sub_multiple,
    "algebra__linear_1d": linear_1d,
    "algebra__linear_2d": linear_2d,
}
FOCUS_MODULES = tuple(sorted(PARSERS))


def parse(module: str, question: str) -> Problem:
    if module not in PARSERS:
        raise Unparsed(f"no parser for {module}")
    return PARSERS[module](question)
