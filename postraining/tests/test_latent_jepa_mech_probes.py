"""``mech_probes``: probe targets, splits, controls and the batched logistic
probe, on synthetic data (CPU; no model)."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa import mech_probes as MP
from postraining.latent_jepa import mech_variables as MV


def test_targets_are_class_ids():
    p = MV.parse("numbers__place_value", "What is the hundreds digit of 34372?")
    assert MP.targets(p) == {"place": 2, "length": 5, "left_index": 2, "digit": 3}
    q = MV.parse("comparison__pair", "Is 93/26 greater than 3?")
    assert MP.targets(q) == {"relation": 2, "cmp": 2, "answer_code": 3}
    r = MV.parse("algebra__linear_1d", "Solve 2*x = 3 for x.")
    assert MP.targets(r)["solution_mod10"] == -1  # 3/2 is not an integer: dropped


def test_round_exponents_are_classes():
    # A negative class id means "undefined, dropped": decimal places must not be.
    for q in ("Round 3.14159 to two decimal places.", "Round 1234 to the nearest 100.", "Round -0.5 to 1 dp."):
        t = MP.targets(MV.parse("numbers__round_number", q))
        assert all(v >= 0 for v in t.values())


def test_splits_are_deterministic_and_grouped():
    qs = [f"What is the {p} digit of {n}?" for p in ("units", "tens", "hundreds") for n in (123, 4567, 89012, 345678)]
    ps = [MV.parse("numbers__place_value", q) for q in qs]
    a, b = MP.split_masks(ps, qs), MP.split_masks(ps, qs)
    assert all((a[k] == b[k]).all() for k in a)
    # A template is wholly train or wholly test.
    for t in {p.template for p in ps}:
        rows = [i for i, p in enumerate(ps) if p.template == t]
        assert len(set(a["template"][rows])) == 1
    assert (a["range"] == np.array([p.variables["length"] == 6 for p in ps])).all()


def test_control_labels_are_a_function_of_the_key():
    y = np.array([0, 1, 0, 1, 2, 2])
    keys = ["a", "a", "b", "b", "c", "a"]
    c = MP.control_labels(y, keys, 0)
    assert c[0] == c[1] == c[5] and c[2] == c[3]


def test_probe_reads_a_linear_code_and_not_noise():
    rng = np.random.default_rng(0)
    n, d = 600, 32
    y = rng.integers(0, 4, n)
    signal = rng.normal(size=(n, d)).astype(np.float32)
    signal[:, 0] += 3 * (y == 1)
    signal[:, 1] += 3 * (y == 2)
    signal[:, 2] += 3 * (y == 3)
    noise = rng.normal(size=(n, d)).astype(np.float32)
    x = torch.as_tensor(np.stack([signal, noise]))
    test = np.arange(n) % 3 == 0
    out = MP.probe_cells(x, y, ~test, test, 4, np.random.default_rng(0))
    assert out["accuracy"][0] > 0.85 and out["accuracy"][1] < 0.4
    assert out["lo"][0] <= out["accuracy"][0] <= out["hi"][0]
    # The code is 3-dimensional: rank 4 recovers it, rank 1 cannot separate 4 classes as well.
    assert out["rank4"][0] > 0.8 and out["rank1"][0] < out["rank4"][0]
    assert (out["grad_norm"] < 1e-2).all()


def test_surface_features_count_tokens():
    f = MP.surface_features(["What is 12?", "What is 2?"])
    assert f.shape[0] == 2 and f[0].sum() == f[1].sum() + 1
