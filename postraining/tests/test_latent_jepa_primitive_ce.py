import numpy as np
import torch

from postraining.latent_jepa.primitive_ce import ROWS, Cycle, question_form, self_fed_inputs


def test_cycle_covers_a_source_before_repeating_and_is_seeded():
    a = Cycle(10, 3)
    first = a.take(10)
    assert sorted(first.tolist()) == list(range(10))
    assert a.take(25).shape == (25,)
    assert np.array_equal(Cycle(10, 3).take(10), first)


def test_only_answer_inputs_with_a_target_are_replaced():
    e = torch.zeros(1, 4, 2)
    mu = torch.ones(1, 4, 2)
    targets = torch.tensor([[False, True, True, False]])  # outputs 1 and 2 predict answer tokens 2 and 3
    pick = torch.tensor([[True, True, False]])
    out = self_fed_inputs(e, mu, targets, pick)
    assert out[0, :, 0].tolist() == [0, 0, 1, 0]  # output 1 feeds input 2; output 0 has no target; output 2 was not picked


def test_batch_is_half_the_recipes_plan_rows_with_verified_rows_filling_it():
    assert dict(ROWS) == {"plan": 64, "steps": 32, "table": 32}
    assert sum(n for _, n in ROWS) == 128


def test_every_spelling_of_one_operation_shares_a_form():
    assert question_form("3 + 9") == question_form("9 + 3") == question_form("Calculate 3 + 9.")
    assert question_form("3 - 9") == question_form("3 + -9")
    assert question_form("(-3)*4") == question_form("4*(-3)")
    assert question_form("6/3") != question_form("3/6")
    assert question_form("1 + 2 + 3") is None
    assert question_form("Solve 2*x = 4 for x.") is None
