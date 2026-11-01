from fractions import Fraction

from postraining.latent_jepa.chain_ceiling import evaluate, next_step, parse, read_answer, show, substitute, verified


def reduce_all(question):
    tree, seen = parse(question), []
    while not isinstance(tree, Fraction):
        step = next_step(tree)
        seen.append(show(step))
        tree = substitute(tree, evaluate(step))
    return seen, tree


def test_corpus_questions_verify_against_their_answers():
    for q, a in (("1 + -3 + 1 - (-5 - -2)", "2"), ("-5 + (7 + 3 - (8 + -5))", "2"), ("Calculate 3/((2/(-4))/(8/12)).", "-4"),
                 ("(-6)/9*(-39)/(-13)", "-2"), ("What is 9/(72/(-112)) + 9?", "-5"), ("Calculate ((-2233)/(-315) - 7)/(2/(-10)).", "-4/9")):
        assert verified(q, a) is not None, q
    assert verified("1 + 1", "3") is None
    assert verified("Solve p - 19 + 24 = 0 for p.", "-5") is None
    assert verified("7", "7") is None


def test_reduction_goes_leftmost_innermost_and_lands_on_the_value():
    seen, value = reduce_all("-5 + (7 + 3 - (8 + -5))")
    assert seen == ["7 + 3", "8 + -5", "10 - 3", "-5 + 7"]
    assert value == 2
    seen, value = reduce_all("1 + -3 + 1")
    assert seen == ["1 + -3", "-2 + 1"]
    assert value == -1


def test_text_round_trips_through_the_parser_with_fractions_and_precedence():
    for q in ("(2/(-4))/(8/12)", "1 - (2 - 3)", "(1 + 2)*3", "6/(2*3)", "-(1 + 2) + 4"):
        tree = parse(q)
        assert evaluate(parse(show(tree))) == evaluate(tree), q
    assert show(substitute(parse("(1/2 + 1/3) + 1"), Fraction(1, 2))) == "(1/2) + 1/3 + 1"


def test_answers_read_as_values_and_junk_does_not():
    assert read_answer("-4/9") == Fraction(-4, 9)
    assert read_answer("0.25") == Fraction(1, 4)
    assert read_answer(None) is None
    assert read_answer("b") is None
    assert read_answer("1/0") is None
