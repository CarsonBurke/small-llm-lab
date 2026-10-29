"""``mech_rollout``'s key-visibility rules for the causal-path conditions
(CPU; pure mask logic, no model)."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa import mech_rollout as MR

SLOTS = 3


def keys(dual: str | None = None, at: int = 1):
    """Two prompt keys, then the slots (slot ``at`` duplicated as a dual mode keeps it)."""
    slot, audience = [-1, -1], [MR.ALL, MR.ALL]
    for s in range(SLOTS):
        kept = MR.dual_choice(dual)[0] if dual and s == at else [("clean", MR.ALL)]
        for _, a in kept:
            slot.append(s)
            audience.append(a)
    valid = torch.ones(1, len(slot), dtype=torch.bool)
    valid[0, 0] = False  # a left pad
    return valid, torch.tensor(slot), torch.tensor(audience)


def seen(plan, query, query_slot=-1, dual=None):
    valid, slot, audience = keys(dual, plan.slots[0] if plan.slots else 1)
    return MR.visible(valid, slot, audience, plan, query, query_slot, SLOTS)[0].tolist()


def test_no_plan_sees_every_real_key():
    assert seen(MR.PathPlan(), "slot", 2) == [False, True, True, True, True]
    assert seen(MR.PathPlan(), "readout") == [False, True, True, True, True]


def test_kv_readout_separates_the_readout_path():
    d = torch.zeros(1, SLOTS, 4)
    plan = MR.PathPlan("kv_readout", (1,), d)
    # keys: pad, prompt, slot0, slot1 clean (slot queries), slot1 donor (readout), slot2
    assert seen(plan, "slot", 2, "kv_readout") == [False, True, True, True, False, True]
    assert seen(plan, "readout", dual="kv_readout") == [False, True, True, False, True, True]
    assert MR.dual_choice("kv_readout")[1] == "clean"
    plan = MR.PathPlan("kv_slots", (1,), d)
    assert seen(plan, "slot", 2, "kv_slots") == [False, True, True, True, False, True]
    assert seen(plan, "readout", dual="kv_slots") == [False, True, True, False, True, True]
    assert MR.dual_choice("kv_slots")[0] == [("donor", MR.SLOTS), ("clean", MR.READOUT)]


def test_recurrence_and_kv_all_swap_complementary_paths():
    assert MR.dual_choice("recurrence") == ([("clean", MR.ALL)], "donor")
    assert MR.dual_choice("kv_all") == ([("donor", MR.ALL)], "clean")


def test_knockouts_hide_one_slot_from_their_audience():
    assert seen(MR.PathPlan("knockout_all", (1,)), "slot", 2) == [False, True, True, False, True]
    assert seen(MR.PathPlan("knockout_all", (1,)), "readout") == [False, True, True, False, True]
    assert seen(MR.PathPlan("knockout_readout", (1,)), "slot", 2) == [False, True, True, True, True]
    assert seen(MR.PathPlan("knockout_readout", (1,)), "readout") == [False, True, True, False, True]
    assert seen(MR.PathPlan("knockout_slots", (1,)), "slot", 2) == [False, True, True, False, True]
    assert seen(MR.PathPlan("knockout_slots", (1,)), "readout") == [False, True, True, True, True]


def test_knockout_of_every_slot_leaves_the_readout_the_question():
    plan = MR.PathPlan("knockout_readout", tuple(range(SLOTS)))
    assert seen(plan, "readout") == [False, True, False, False, False]
    assert seen(plan, "slot", 2) == [False, True, True, True, True]


def test_latest_only_keeps_the_prompt_and_one_slot():
    plan = MR.PathPlan("latest_only")
    assert seen(plan, "slot", 2) == [False, True, False, True, False]
    assert seen(plan, "slot", 0) == [False, True, False, False, False]
    assert seen(plan, "readout") == [False, True, False, False, True]


def test_step_mask_appends_causal_new_keys():
    m = MR._step_mask(torch.tensor([[False, True]]), 2)
    assert m.shape == (1, 1, 2, 4)
    assert m[0, 0].tolist() == [[False, True, True, False], [False, True, True, True]]


def test_plans_validate():
    with pytest.raises(ValueError):
        MR.PathPlan("kv_all", (1,))
    with pytest.raises(ValueError):
        MR.PathPlan("knockout_all")
    with pytest.raises(ValueError):
        MR.PathPlan("knockout_all", (1,), torch.zeros(1, SLOTS, 4))
    with pytest.raises(ValueError):
        MR.PathPlan("latest_only", (1,))
    with pytest.raises(ValueError):
        MR.PathPlan("kv_all", (3,), torch.zeros(1, SLOTS, 4))  # the donor lacks slot 3
    with pytest.raises(ValueError):
        MR.PathPlan("bogus")
