"""``mech_causal``'s CPU parts: the subspace fit and the condition deltas
(synthetic captured states; no model)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from postraining.latent_jepa import mech_causal as MC
from postraining.latent_jepa.mech_capture import LAYER_NAMES, column_names


def test_deltas_partition_and_match_norms():
    g = torch.Generator().manual_seed(0)
    x, xd, xs = torch.randn(50, 16, generator=g), torch.randn(50, 16, generator=g), torch.randn(50, 16, generator=g)
    u, _ = torch.linalg.qr(torch.randn(16, 3, generator=g))
    d = MC.deltas(x, xd, xs, u, g)
    assert torch.allclose(d["probe"] + d["complement"], d["whole"], atol=1e-6)
    assert torch.allclose(d["matched"].norm(dim=1), d["probe"].norm(dim=1), atol=1e-5)
    assert torch.allclose(d["probe"] @ u @ u.T, d["probe"], atol=1e-5)  # inside span(U)
    assert torch.allclose(d["complement"] @ u, torch.zeros(50, 3), atol=1e-5)
    assert (d["none"] == 0).all()
    # random frames: each a rank-3 projection of the same difference, not U's
    assert not torch.allclose(d["random"], d["probe"], atol=1e-3)
    assert (d["random"].norm(dim=1) <= d["whole"].norm(dim=1) + 1e-5).all()


def test_fit_subspace_swaps_the_probe_read(tmp_path):
    rng = np.random.default_rng(0)
    slots, n = 8, 512
    qs = [f"What is the {p} digit of {rng.integers(10**5, 10**6)}?" for p in
          rng.choice(["units", "tens", "hundreds", "thousands"], n)]
    places = {"units": 0, "tens": 1, "hundreds": 2, "thousands": 3}
    y = np.array([places[q.split()[3]] for q in qs])
    cols, d = column_names(slots), 32
    resid = rng.normal(size=(n, len(cols), len(LAYER_NAMES), d)).astype(np.float16)
    resid[:, cols.index("slot3"), 2, :3] += 4 * np.eye(4)[y][:, 1:]  # a 3-dim code of the place
    (tmp_path / "ck").mkdir()
    np.save(tmp_path / "ck" / "resid.npy", resid)
    prompts = pd.DataFrame({"module": "numbers__place_value", "question": qs})
    spec = {"id": "t", "module": "numbers__place_value", "variable": "place", "target": "place", "slot": 3,
            "layer": "block2", "rank": 3, "l2": 1e-2}
    sub = MC.fit_subspace(tmp_path, "ck", prompts, spec, cols)
    u = sub["U"]
    assert u.shape == (d, 3) and torch.allclose(u.T @ u, torch.eye(3), atol=1e-5)
    # The code lives in the first three coordinates: U spans (nearly) them.
    assert float((u[:3] ** 2).sum()) > 2.4  # a random 3-frame would hold about 9/32
    assert sub["fit_accuracy"] > 0.95 and sub["n_fit"] == n
    with pytest.raises(SystemExit):
        MC.fit_subspace(tmp_path, "ck", prompts, {**spec, "rank": 4}, cols)  # 4 classes: centred rank 3


def test_validate_spec_rejects_unknown_sites():
    good = {"id": "a", "module": "numbers__place_value", "variable": "place", "target": "place", "slot": 3,
            "layer": "z", "rank": 2, "l2": 0.01}
    primary = {**good, "primary": True, "plausible_effect": 0.2}

    def plan(specs, family, labels=("a", "b"), **over):
        return {"schema": MC.SPEC_SCHEMA, "primary_labels": list(labels), "site_checkpoint": labels[0],
                "holm_family": family, "familywise_alpha": 0.05,
                "mde": {"p0": 0.02, "alpha": 0.05 / max(family, 1), "power": 0.8}, "specs": specs, **over}

    assert MC.validate_spec(plan([primary], 4), 8, ["a", "b"]) == [primary]
    for bad_plan in (plan([primary], 2),  # the family size is pre-registered
                     {**plan([primary], 4), "mde": {}},  # so is the power rule
                     {**plan([primary], 4), "schema": "other"},
                     plan([primary], 4, labels=("a", "c")),  # the primary checkpoints are --primary
                     {**plan([primary], 4), "site_checkpoint": "z"},
                     {**plan([primary], 4), "familywise_alpha": 0.1},  # the MDE level is alpha / family
                     plan([{**good, "primary": True}], 4)):  # a primary spec pre-registers its effect
        with pytest.raises(SystemExit):
            MC.validate_spec(bad_plan, 8, ["a", "b"])
    for bad in ({**good, "layer": "block9"}, {**good, "slot": 8}, {**good, "variable": "carry"},
                {**good, "slot": 7, "layer": "h"}, {**good, "slot": 7, "layer": "block4"}):
        with pytest.raises(SystemExit):
            MC.validate_spec(plan([bad], 0, labels=("a",)), 8, ["a"])
    MC.validate_spec(plan([{**good, "slot": 6, "layer": "h"}], 0, labels=("a",)), 8, ["a"])
    with pytest.raises(SystemExit):
        MC.validate_spec(plan([good, good], 0, labels=("a",)), 8, ["a"])
    json.dumps(good)


def test_power_label_compares_the_mde_with_the_ceiling_over_p0():
    conv = {"p0": 0.02, "alpha": 0.0025, "power": 0.8}
    mde = MC.ST.mde(400, 0.02, 0.0025)
    assert not MC.power_label(400, 0.02 + mde + 1e-9, conv)["underpowered"]
    assert MC.power_label(400, 0.02 + mde - 0.005, conv)["underpowered"]  # the ceiling minus p0 is short
    assert MC.power_label(400, mde, conv)["underpowered"]  # a rate, not a difference: p0 counts
    zero = MC.power_label(0, 0.5, conv)
    assert zero["underpowered"] and zero["mde"] != zero["mde"]  # nan: nothing is detectable at N = 0
