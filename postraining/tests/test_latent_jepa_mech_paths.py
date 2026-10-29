"""``mech_paths``'s CPU parts: the conditions, donor pairing, spec contract
and summary (synthetic outcomes; no model)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from postraining.latent_jepa import mech_c1_spec as S
from postraining.latent_jepa import mech_paths as P
from postraining.latent_jepa.mech_rollout import DUAL_MODES, PathPlan

SLOTS = 3


def test_conditions_and_their_nulls():
    conds = P.conditions(SLOTS)
    assert list(conds)[:len(P.PRIMARY_CONDITIONS)] == list(P.PRIMARY_CONDITIONS)
    assert len(conds) == len(P.PRIMARY_CONDITIONS) + SLOTS * len(P.SLOT_MODES) - len(P.LAST_SLOT_NULLS)
    # structural identities and nulls are not run
    assert not {"recurrence_all", "kv_all_all", f"recurrence_s{SLOTS - 1}", f"kv_slots_s{SLOTS - 1}"} & set(conds)
    assert f"kv_all_s{SLOTS - 1}" in conds and f"kv_slots_s{SLOTS - 2}" in conds
    assert conds["kv_readout_all"] == ("kv_readout", (0, 1, 2)) and conds["recurrence_s1"] == ("recurrence", (1,))
    for name, (mode, at) in conds.items():
        assert P.null_of(name, mode) == (f"{name}_null" if mode in DUAL_MODES else "none")
        PathPlan(mode, at, torch.zeros(1, SLOTS, 2) if mode in DUAL_MODES or mode == "full" else None)


def test_pair_within_takes_a_different_answer():
    answers = ["1", "1", "2", "3", "1"]
    d = P.pair_within(answers, np.random.default_rng(0))
    assert all(answers[j] != answers[i] and j != i for i, j in enumerate(d))
    assert (P.pair_within(["1", "1"], np.random.default_rng(0)) == -1).all()


def spec(primary=("ck",)):
    modules = P.PRIMARY_MODULES
    return S.build_paths({m: (0.4, 90) for m in modules}, {m: (0.6, 90) for m in modules}, "ck", list(primary))


def test_build_paths_validates():
    p = spec()
    assert p["holm_family"] == len(P.PRIMARY_MODULES) * len(P.PRIMARY_CONDITIONS)
    effects = {s["condition"]: s["plausible_effect"] for s in p["specs"]}
    assert effects["latest_only"] == 0.6 and effects["kv_readout_all"] == 0.4 and "kv_all_all" not in effects
    assert P.validate_spec(p, ["ck"]) == p["specs"]
    with pytest.raises(SystemExit):
        P.validate_spec({**p, "specs": p["specs"][1:]}, ["ck"])
    with pytest.raises(SystemExit):
        P.validate_spec(p, ["ck", "other"])


def frame(n=60, moved=("kv_readout_all",)):
    rng = np.random.default_rng(0)
    rows = []
    names = ["none", *P.conditions(SLOTS)]
    names += [f"{c}_null" for c, (m, _) in P.conditions(SLOTS).items() if m in DUAL_MODES]
    for module in P.PRIMARY_MODULES[:-1]:  # the last primary module has no recipients
        for c in names:
            changed = rng.random(n) < (0.5 if c in moved else 0.0)
            rows += [{"checkpoint": "ck", "module": module, "condition": c, "row": i, "donor_index": i // 2,
                      "changed": bool(changed[i]), "is_donor": bool(changed[i]), "correct": not changed[i]}
                     for i in range(n)]
    return pd.DataFrame(rows)


def test_summarize_scores_against_the_nulls_and_keeps_the_family():
    p = spec()
    out = P.summarize(frame(), p, ["ck"], SLOTS, 0)
    fam = out["primary"]
    assert len(fam) == p["holm_family"]
    untested = [c for c in fam if c.get("untested")]
    assert len(untested) == len(P.PRIMARY_CONDITIONS) and {c["module"] for c in untested} == {P.PRIMARY_MODULES[-1]}
    moved = [c for c in fam if c["moves_answers_under_holm"]]
    assert {c["condition"] for c in moved} == {"kv_readout_all"} and len(moved) == len(P.PRIMARY_MODULES) - 1
    m = out["modules"][f"ck/{P.PRIMARY_MODULES[0]}"]
    assert m["contrasts"]["kv_readout_all"]["null"] == "kv_readout_all_null"
    assert m["contrasts"]["latest_only"]["null"] == "none"
    assert m["contrasts"]["kv_readout_all"]["power"]["n"] == 60
