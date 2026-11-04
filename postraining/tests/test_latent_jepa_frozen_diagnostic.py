"""Deterministic metadata/analytic proxy tests; no neural model executes."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa.frozen_diagnostic import (
    FrozenEngine, boundary_distances, conditions, critic_precision, direction_summary, make_noise,
    goal_gradients, pad_rows, repeat_caches, stream_seed, tensor_digest, validate_protocol,
)
from postraining.latent_jepa.vocab import Bytes


def test_noise_streams_are_independent_and_prefix_order_does_not_change_fields():
    first, identity = make_noise(0, "p003_first_t0", "measurement", (8, 6, 3), "cpu")
    selection, selection_identity = make_noise(0, "p003_first_t0", "selection", (8, 6, 3), "cpu")
    make_noise(0, "p001_later_t2", "measurement", (8, 6, 3), "cpu")
    again, again_identity = make_noise(0, "p003_first_t0", "measurement", (8, 6, 3), "cpu")
    assert torch.equal(first, again) and identity == again_identity
    assert identity["seed"] != selection_identity["seed"] and not torch.equal(first, selection)
    assert len({stream_seed(0, "prefix", name) for name in ("selection", "direction", "measurement", "random")}) == 4
    assert tensor_digest(first) == identity["sha256"]
    assert tensor_digest(first.reshape(8, 18)) != tensor_digest(first)


def test_signed_condition_product_and_explicit_wrong_abstention():
    radii = [0.005, 0.01, 0.02, 0.2]
    grid = conditions(radii)
    assert grid[0] == {"direction": "baseline", "radius": 0.0, "sign": 0}
    observed = {(x["direction"], x["radius"], x["sign"]) for x in grid[1:]}
    assert observed == set(product(("gold", "wrong", "random"), radii, (-1, 1)))
    without_wrong = conditions(radii, has_wrong=False)
    assert len(grid) == 25 and len(without_wrong) == 17
    assert not any(row["direction"] == "wrong" for row in without_wrong)


def test_mean_direction_averages_raw_gradients_before_normalizing():
    gradient = torch.tensor([[100.0, 0.0], [0.0, 1.0]])
    unit, summary = direction_summary(gradient)
    expected = torch.tensor([50.0, 0.5])
    torch.testing.assert_close(unit, expected / expected.norm())
    assert summary["vector"] == [50.0, 0.5]
    assert summary["split_half_cosine"] == 0
    zero, zero_summary = direction_summary(torch.zeros(4, 2))
    assert torch.equal(zero, torch.zeros(2))
    assert zero_summary["zero"] and zero_summary["split_half_cosine"] is None
    tiny, tiny_summary = direction_summary(torch.full((4, 2), 1e-30))
    assert not tiny_summary["zero"]
    torch.testing.assert_close(tiny.double().norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-7, rtol=0)


def test_prototype_boundary_is_exact_and_zero_direction_is_not_a_crossing():
    prototypes = torch.tensor([[-1.0], [1.0]])
    actions = torch.tensor([[-0.25], [0.2]])
    right = boundary_distances(actions, torch.tensor([1.0]), prototypes)
    assert float(right[0]) == pytest.approx(0.25)
    assert torch.isinf(right[1])
    left = boundary_distances(actions, torch.tensor([-1.0]), prototypes)
    assert torch.isinf(left[0]) and float(left[1]) == pytest.approx(0.2)
    assert torch.isinf(boundary_distances(actions, torch.tensor([0.0]), prototypes)).all()


def test_cache_repetition_does_not_mutate_fixed_history_when_new_keys_append():
    fixed = [{"k": torch.arange(6.0).reshape(1, 1, 3, 2), "v": torch.ones(1, 1, 3, 2)}]
    expanded = repeat_caches(fixed, 4)
    expanded[0]["k"] = torch.cat([expanded[0]["k"], torch.zeros(4, 1, 1, 2)], dim=2)
    assert fixed[0]["k"].shape == (1, 1, 3, 2)
    assert expanded[0]["k"].shape == (4, 1, 4, 2)
    torch.testing.assert_close(expanded[0]["k"][:, :, :3], fixed[0]["k"].expand(4, -1, -1, -1))


def analytic_engine():
    """A deterministic threshold automaton, with no parameters or neural layers."""
    engine = object.__new__(FrozenEngine)
    engine.device = torch.device("cpu")
    engine.actor = SimpleNamespace(cfg=SimpleNamespace(max_len=12))
    engine.env = SimpleNamespace(max_answer=4, vocab=Bytes())
    engine.scale = 1.0
    engine.max_rows = 4

    def decoder(action):
        logits = torch.full((len(action), Bytes.size), -100.0)
        logits[:, ord("x")] = action[:, 0]
        logits[:, Bytes.end_answer] = -action[:, 0]
        return logits

    def predict(action, **kwargs):
        return torch.zeros_like(action), None

    engine.decoder = decoder
    engine.decode = decoder
    engine.rollout_actor = SimpleNamespace(predict=predict)
    return engine


def test_absolute_slot_noise_coupling_survives_eos_and_scenario_chunking():
    engine = analytic_engine()
    state = {"t": 1, "prompt_length": 3, "valid": torch.ones(1, 4, dtype=torch.bool),
             "actor_caches": [], "past_tokens": [ord("a")]}
    current = torch.tensor([[-1.0], [1.0], [1.0], [1.0]])
    noise = torch.tensor([[[9.0], [8.0], [7.0], [6.0]],
                          [[9.0], [8.0], [-1.0], [1.0]],
                          [[9.0], [8.0], [1.0], [-1.0]],
                          [[9.0], [8.0], [1.0], [1.0]]])
    together = engine.continue_actions(state, current, noise, "ax")
    separate = [engine.continue_actions(state, current[start:start+2], noise[start:start+2], "ax")
                for start in (0, 2)]
    assert together["answers"] == ["a", "ax", "axx", None]
    assert together["outcomes_gold"] == [0, 1, 0, 0]
    assert together["answers"] == sum((part["answers"] for part in separate), [])
    assert together["current_tokens"] == sum((part["current_tokens"] for part in separate), [])


def protocol():
    return {"schema": "latent_jepa_frozen_diagnostic/v1", "training": {
        "actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
        "training_data_passes": 0, "learned_v": False, "optimizer": None},
        "families": ["action", "mean"], "directions": ["gold", "wrong", "random"],
        "continuations": 64, "measurement_continuations": 64, "selection_continuations": 64,
        "direction_samples": 64, "precision": "actor_fp32_tf32_critic_fp32_ieee", "max_batch_rows": 1024,
        "radii": [.005, .01, .02, .2], "primary_radius": .01,
        "panel_prompts": 128, "scale": .05, "protocol_seconds": 840}


def test_protocol_rejects_training_and_ambiguous_measurement_budget():
    baseline = protocol()
    validate_protocol(baseline)
    training = deepcopy(baseline)
    training["training"]["actor_updates"] = 1
    with pytest.raises(ValueError, match="training"):
        validate_protocol(training)
    mismatch = deepcopy(baseline)
    mismatch["measurement_continuations"] += 1
    with pytest.raises(ValueError, match="ambiguous"):
        validate_protocol(mismatch)
    bad_direction = deepcopy(baseline)
    bad_direction["direction_samples"] = 1
    with pytest.raises(ValueError, match="sample"):
        validate_protocol(bad_direction)


def test_fixed_batch_padding_duplicates_without_reordering_real_rows():
    value = torch.arange(6).reshape(3, 2)
    padded = pad_rows(value, 8)
    assert torch.equal(padded[:3], value)
    assert torch.equal(padded[3:], value[:1].expand(5, -1))
    with pytest.raises(ValueError):
        pad_rows(value, 2)


def test_single_vjp_on_independent_goal_copies_matches_fresh_scalar_forwards():
    actions = torch.tensor([[.2, -.7], [.4, .5], [-.1, 1.3]], dtype=torch.float64)

    def probabilities(value):
        gold = (value[:, 0] + 2*value[:, 1]).sigmoid()
        wrong = (-value[:, 0] + value[:, 1].square()).sigmoid()
        return torch.stack([gold, wrong], -1)

    duplicated = pad_rows(torch.cat([actions, actions]), 16).detach().requires_grad_(True)
    observed = goal_gradients(probabilities(duplicated), duplicated, len(actions))
    for goal in range(2):
        fresh = actions.detach().clone().requires_grad_(True)
        expected = torch.autograd.grad(probabilities(fresh)[:, goal].sum(), fresh)[0]
        torch.testing.assert_close(observed[goal], expected)
    assert not torch.allclose(observed[0], observed[1])


def test_gradient_duplication_budget_is_predeclared():
    too_small = protocol()
    too_small["max_batch_rows"] = 192  # 2*selection fits; 4*D does not.
    with pytest.raises(ValueError, match="batching"):
        validate_protocol(too_small)


def test_complementary_goal_gradients_do_not_cancel_on_duplicated_leaves():
    actions = torch.tensor([[-.3], [.6]], dtype=torch.float64)
    live = pad_rows(torch.cat([actions, actions]), 8).detach().requires_grad_(True)
    gold = live[:, 0].sigmoid()
    gradients = goal_gradients(torch.stack([gold, 1-gold], -1), live, len(actions))
    assert (gradients[0] > 0).all() and (gradients[1] < 0).all()
    torch.testing.assert_close(gradients[0], -gradients[1])


def test_critic_precision_restores_actor_mode_normally_nested_and_on_exception():
    original = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with critic_precision():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            with critic_precision():
                assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        with pytest.raises(RuntimeError, match="expected"):
            with critic_precision():
                assert torch.backends.cuda.matmul.allow_tf32 is False
                raise RuntimeError("expected")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        torch.backends.cuda.matmul.allow_tf32 = False
        with critic_precision():
            assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original


def test_protocol_rejects_old_uniform_tf32_precision_mode():
    old = protocol()
    old["precision"] = "fp32_tf32"
    with pytest.raises(ValueError, match="precision"):
        validate_protocol(old)

