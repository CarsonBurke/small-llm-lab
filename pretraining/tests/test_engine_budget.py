import pytest

from pretraining.train import parse_args

COMMON = "--family hnet --variant v1 --name contract".split()


def test_a_step_budget_sets_the_step_count():
    _, args = parse_args([*COMMON, "--step-budget", "280"])
    assert args.steps == 280


def test_the_two_budgets_are_alternatives():
    with pytest.raises(SystemExit, match="alternatives"):
        parse_args([*COMMON, "--step-budget", "280", "--time-budget", "600"])
