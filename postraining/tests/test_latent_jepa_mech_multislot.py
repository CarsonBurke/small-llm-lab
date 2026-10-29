"""``mech_multislot``'s CPU parts: the online patches of each condition and
the spec contract (synthetic states; no model)."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa import mech_c1_spec as S
from postraining.latent_jepa import mech_multislot as MS
from postraining.latent_jepa.mech_capture import LAYER_NAMES
from postraining.latent_jepa.mech_rollout import THOUGHT

SITES = [{"slot": 1, "layer": "block2", "rank": 2, "l2": 0.01}, {"slot": 4, "layer": "z", "rank": 1, "l2": 0.1}]


def patches_of(cond, seed=0):
    g = torch.Generator().manual_seed(1)
    n, d = 20, 12
    us = [torch.linalg.qr(torch.randn(d, x["rank"], generator=g))[0] for x in SITES]
    donor = [torch.randn(n, d, generator=g) for _ in SITES]
    same = [torch.randn(n, d, generator=g) for _ in SITES]
    zd = torch.randn(n, 8, d, generator=g)
    v = torch.randn(n, d, generator=g)
    out = MS.condition_patches(cond, SITES, us, donor, same, zd, torch.Generator().manual_seed(seed))
    return out, us, donor, same, zd, v


@pytest.mark.parametrize("cond", MS.CONDITIONS)
def test_patches_name_every_site(cond):
    out, *_ = patches_of(cond)
    if cond == "none":
        assert out == []
        return
    if cond == "whole_all_z":
        assert [(layer, s) for layer, s, _ in out] == [(THOUGHT, s) for s in range(8)]
        return
    want = [(THOUGHT, 1), (THOUGHT, 4)] if cond == "whole_z" else [(LAYER_NAMES.index("block2"), 1), (THOUGHT, 4)]
    assert [(layer, s) for layer, s, _ in out] == want


def test_patch_semantics():
    probe, us, donor, same, zd, v = patches_of("probe")
    for (_, _, fn), u, xd in zip(probe, us, donor):
        y = fn(v)
        assert torch.allclose((y - v) @ u @ u.T, y - v, atol=1e-5)  # moves only inside span(U)
        assert torch.allclose((y - xd) @ u, torch.zeros(len(v), u.shape[1]), atol=1e-5)  # takes the donor's U-part
    comp, *_ = patches_of("complement")
    for (_, _, fp), (_, _, fc), xd in zip(probe, comp, donor):
        assert torch.allclose(fp(v) + fc(v) - v, xd, atol=1e-5)  # probe + complement = whole
    matched, *_ = patches_of("matched")
    for (_, _, fp), (_, _, fm) in zip(probe, matched):
        assert torch.allclose((fm(v) - v).norm(dim=1), (fp(v) - v).norm(dim=1), atol=1e-5)
    rand, *_ = patches_of("random")
    for (_, _, fr), (_, _, fp), xd in zip(rand, probe, donor):
        delta = fr(v) - v
        assert (delta.norm(dim=1) <= (xd - v).norm(dim=1) + 1e-5).all()
        assert not torch.allclose(delta, fp(v) - v, atol=1e-3)
    sv, *_ = patches_of("same_value")
    for (_, _, fn), u, xs in zip(sv, us, same):
        assert torch.allclose((fn(v) - xs) @ u, torch.zeros(len(v), u.shape[1]), atol=1e-5)
    whole, *_ = patches_of("whole")
    for (_, _, fn), xd in zip(whole, donor):
        assert torch.equal(fn(v), xd)
    wz, *_ = patches_of("whole_z")
    for (_, s, fn) in wz:
        assert torch.equal(fn(v), zd[:, s])
    # the random controls depend on the seed only through the generator
    a, *_ = patches_of("random", seed=3)
    b, *_ = patches_of("random", seed=3)
    assert torch.equal(a[0][2](v), b[0][2](v))


def plan(slot_sites=None):
    sites = [{**x, "split": "template", "selectivity": 0.3, "accuracy": 0.9, "lo": 0.85, "control_accuracy": 0.5,
              "majority": 0.3, "n_train": 300} for x in SITES]
    per = {}
    for m, v in S.PRIMARY:
        per.setdefault(m, {})[v] = slot_sites or [{**sites[0], "decodable": True}, {**sites[1], "decodable": True},
                                                  {**sites[1], "slot": 6, "decodable": False}]
    modules = sorted({m for m, _ in S.PRIMARY})
    return S.build_multislot({"slot_sites": {"ck": per}}, {m: (0.3, 80) for m in modules}, "ck", ["ck"])


def test_build_multislot_keeps_only_decodable_slots_and_validates():
    p = plan()
    assert p["holm_family"] == 2 * len(S.PRIMARY)
    for s in p["specs"]:
        assert [x["slot"] for x in s["sites"]] == [1, 4] and "decodable" not in s["sites"][0]
        assert s["plausible_effect"] == 0.3
    assert MS.validate_spec(p, 8, ["ck"]) == p["specs"]
    with pytest.raises(SystemExit):
        MS.validate_spec(p, 8, ["other"])
    with pytest.raises(SystemExit):
        MS.validate_spec({**p, "holm_family": 3}, 8, ["ck"])
    bad = {**p, "specs": [{**p["specs"][0], "sites": [{**SITES[0], "slot": 7, "layer": "h"}]}, *p["specs"][1:]]}
    with pytest.raises(SystemExit):
        MS.validate_spec(bad, 8, ["ck"])  # h at the last slot reaches nothing
    with pytest.raises(SystemExit):
        plan([{**SITES[0], "decodable": False}])  # decodable at no slot
