"""Pure support proofs and estimator algebra; no neural model is instantiated."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "zero_support",
    Path(__file__).parents[2] / "scripts/run_latent_jepa_zero_support_projection.py",
)
zero = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(zero)


class ByteEnv:
    def __init__(self):
        self.vocab = SimpleNamespace(end_answer=256, decode=self.decode)

    @staticmethod
    def decode(ids):
        return None if any(x >= 256 for x in ids) else bytes(ids).decode("utf-8")

    @staticmethod
    def prefix_bytes(ids):
        return None if any(x >= 256 for x in ids) else bytes(ids)

    def target_reason(self, gold, past, remaining):
        fixed = self.prefix_bytes(past)
        if fixed is None:
            return "special_in_fixed_prefix"
        if not gold.encode().startswith(fixed):
            return "incompatible_answer_prefix"
        return None


def prefix(reason, hex_value):
    return {
        "gold": "0",
        "gold_support_reason": reason,
        "recoverable": False,
        "remaining_answer_steps": 31,
        "fixed_prefix_bytes_hex": hex_value,
    }


def test_fixed_byte_and_special_proofs_are_independent_of_horizon_or_critic():
    env = ByteEnv()
    mismatch = zero.certify_zero_support(
        prefix("incompatible_answer_prefix", "2d"), {"past_tokens": [45]}, env
    )
    special = zero.certify_zero_support(
        prefix("special_in_fixed_prefix", None), {"past_tokens": [257]}, env
    )
    assert (
        mismatch["true_conditional_gradient"]
        == special["true_conditional_gradient"]
        == "exact_zero_any_future"
    )
    assert mismatch["past_tokens"] == [45]


def test_complete_answer_and_compatible_prefix_cannot_certify_zero():
    env = ByteEnv()
    with pytest.raises(RuntimeError, match="does not certify"):
        zero.certify_zero_support(
            prefix("special_in_fixed_prefix", None), {"past_tokens": [256]}, env
        )
    with pytest.raises(RuntimeError, match="does not certify"):
        zero.certify_zero_support(
            prefix("incompatible_answer_prefix", "30"), {"past_tokens": [48]}, env
        )


def test_zero_return_score_is_exact_zero_and_hybrid_uses_fresh_detached_q():
    eps = torch.tensor([[1.0, 2.0], [-1.0, 1.0], [2.0, -2.0]])
    q = torch.tensor([0.2, 0.5, 0.8], requires_grad=True)
    dq = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], requires_grad=True)
    estimates = zero.estimator_vectors(eps, torch.zeros(3), q, dq, 0.05)
    assert torch.count_nonzero(estimates["score_loo"]) == 0
    residual = -q.detach().double()
    loo = (residual.sum() - residual) / 2
    expected = dq.detach().double() + eps.double() / 0.05 * (residual - loo)[:, None]
    torch.testing.assert_close(estimates["hybrid_loo"], expected)
    assert all(not value.requires_grad for value in estimates.values())


def test_gradient_repeat_tiny_policy_rejects_exact_zero_nonzero_mismatch():
    assert zero.gradient_repeat(torch.zeros(2, 2), torch.zeros(2, 2))["pass"]
    mismatch = zero.gradient_repeat(torch.zeros(2, 2), torch.full((2, 2), 1e-15))
    assert (
        mismatch["both_tiny"]
        and mismatch["exact_zero_mismatch"]
        and not mismatch["pass"]
    )
    tiny = zero.gradient_repeat(torch.full((2, 2), 1e-15), torch.full((2, 2), -1e-15))
    assert tiny["both_tiny"] and tiny["pass"] and tiny["absolute_error"] > 0


def test_meaningful_gradient_repeat_requires_relative_and_angle_bounds():
    first = torch.tensor([[1.0, 0.0]])
    assert zero.gradient_repeat(first, first * 1.001)["pass"]
    assert not zero.gradient_repeat(first, first * 1.03)["pass"]
    assert not zero.gradient_repeat(first, torch.tensor([[0.0, 1.0]]))["pass"]


def test_equal_prefix_actor_projection_preserves_zero_reference():
    means = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    gradients = torch.tensor([[2.0, 0.0], [0.0, 4.0]])
    objective = zero.actor_objective(means, gradients, torch.ones(2, dtype=torch.bool))
    (actual,) = torch.autograd.grad(objective, means)
    torch.testing.assert_close(actual, gradients / 2)
    fresh = means.detach().requires_grad_(True)
    (reference,) = torch.autograd.grad(
        zero.actor_objective(
            fresh, torch.zeros_like(fresh), torch.ones(2, dtype=torch.bool)
        ),
        fresh,
    )
    assert not reference.any()
