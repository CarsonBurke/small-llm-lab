"""Scalar/tensor identities only: no neural models or GPU work."""
import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).parents[2]/"scripts/run_latent_jepa_bank_gradients.py"
SPEC = importlib.util.spec_from_file_location("bank_gradients", SCRIPT)
bank = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bank)


def test_leave_one_out_excludes_own_observation():
    values = torch.tensor([1.0, 3.0, 8.0])
    torch.testing.assert_close(bank.leave_one_out(values), torch.tensor([5.5, 4.5, 2.0]))
    with pytest.raises(ValueError):
        bank.leave_one_out(values[:1])


def test_impossible_event_score_is_exactly_zero_and_hybrid_keeps_residual_correction():
    eps = torch.tensor([[-1., .2], [.4, 1.], [.6, -.7]])
    reward = torch.zeros(3)
    q = torch.tensor([.1, .3, .7])
    dq = torch.tensor([[.2, .1], [.5, .3], [-.1, .7]])
    result = bank.estimator_vectors(eps, reward, q, dq, .05)
    assert torch.equal(result["score_loo"], torch.zeros(3, 2, dtype=torch.float64))
    residual = -q.double()
    expected = dq.double() + eps.double()/.05*(residual-bank.leave_one_out(residual))[:, None]
    torch.testing.assert_close(result["hybrid_loo"], expected)
    assert not torch.equal(result["hybrid_loo"], result["pathwise"])


def test_all_estimator_inputs_are_detached():
    eps = torch.randn(4, 2, requires_grad=True)
    reward = torch.tensor([0., 1., 0., 1.], requires_grad=True)
    q = torch.tensor([.2, .4, .7, .8], requires_grad=True)
    dq = torch.randn(4, 2, requires_grad=True)
    assert all(not value.requires_grad for value in bank.estimator_vectors(eps, reward, q, dq, .2).values())


def test_history_packing_strips_old_padding_and_preserves_last_real_query():
    histories = [torch.tensor([[[9.], [1.], [2.]]]), torch.tensor([[[3.], [4.], [5.], [0.]]])]
    masks = [torch.tensor([[False, True, True]]), torch.tensor([[True, True, True, False]])]
    packed, valid = bank.pack_histories(histories, masks, 8)
    assert packed[:, :, 0].tolist() == [[0., 1., 2.], [3., 4., 5.]]
    assert valid.tolist() == [[False, True, True], [True, True, True]]
    assert packed[:, -1, 0].tolist() == [2., 5.]


def test_actor_pullback_scalar_objective_uses_fixed_cohort_count_and_detached_estimates():
    current = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
    estimates = torch.tensor([[.1, .2], [.3, .4], [.5, .6]], requires_grad=True)
    membership = torch.tensor([True, False, True])
    objective = bank.actor_objective(current, estimates, membership)
    derivative = torch.autograd.grad(objective, current)[0]
    torch.testing.assert_close(derivative, estimates.detach()*membership[:, None]/2)
    assert estimates.grad is None
    with pytest.raises(ValueError):
        bank.actor_objective(current, estimates, torch.zeros(3, dtype=torch.bool))


def test_selection_cohort_does_not_read_measurement_rewards():
    impossible = {"recoverable": False, "selection_mean_gold": [0, 0]}
    assert bank.cohort_membership(impossible) == {"all": True, "structurally_irrecoverable": True,
                                                "independent_unreached_recoverable": False}
    eligible = {"recoverable": True, "selection_mean_gold": [0, 0]}
    assert bank.cohort_membership(eligible)["independent_unreached_recoverable"]
    eligible["selection_mean_gold"][0] = 1
    assert not bank.cohort_membership(eligible)["independent_unreached_recoverable"]


def test_coupled_loo_dispersion_is_not_labeled_mean_variance():
    summary = bank.vector_summary(torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64))
    assert summary["mean_norm_squared"] == 13
    assert summary["per_action_dispersion_trace"] == 4
    assert "estimated_mean_variance_trace" not in summary
