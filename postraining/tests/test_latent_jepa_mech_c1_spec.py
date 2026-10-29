"""``mech_c1_spec``: the pre-registered C1 spec from synthetic inputs (CPU)."""

from __future__ import annotations

import json

import pytest

from postraining.latent_jepa import mech_c1_spec as S
from postraining.latent_jepa import mech_causal as MC


def outcome(module, correct, changed_slots, slots=8):
    control = {"reward": 1.0 if correct else 0.0, "answer": "a"}
    return {"module": module, "control": control,
            **{f"foreign_slot{s}": {"answer": "b" if s in changed_slots else "a"} for s in range(slots)}}


def test_foreign_slot_rates_count_only_control_correct_prompts(tmp_path):
    f = tmp_path / "outcomes.jsonl"
    rows = [outcome("m", True, {3}), outcome("m", True, {3, 5}), outcome("m", False, {0, 1, 2})]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rates = S.foreign_slot_rates(f)["m"]
    assert rates[3] == (1.0, 2) and rates[5] == (0.5, 2) and rates[0] == (0.0, 2)


def test_build_takes_the_site_rule_and_the_slot_effect():
    site = {"slot": 3, "layer": "block2", "rank": 2, "l2": 0.01, "selectivity": 0.4, "accuracy": 0.9, "lo": 0.85,
            "control_accuracy": 0.5, "n_train": 300}
    sites = {}
    for m, v in S.PRIMARY:
        sites.setdefault(m, {})[v] = site
    report = {"sites": {"ck": sites}}
    rates = {m: {s: (0.1 * s / 7, 50) for s in range(8)} for m, _ in S.PRIMARY}
    plan = S.build(report, rates, "ck", ["ck"])
    assert plan["holm_family"] == 2 * len(S.PRIMARY)
    assert plan["mde"]["alpha"] == pytest.approx(0.05 / plan["holm_family"])
    assert all(s["slot"] == 3 and s["plausible_effect"] == pytest.approx(0.3 / 7) for s in plan["specs"])
    assert MC.validate_spec(plan, 8, ["ck"]) == plan["specs"]
    del report["sites"]["ck"]["arithmetic__div"]
    with pytest.raises(SystemExit):
        S.build(report, rates, "ck", ["ck"])
