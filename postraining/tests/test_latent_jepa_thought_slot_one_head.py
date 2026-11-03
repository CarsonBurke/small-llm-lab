"""FM6's ridge head, its held-out choice and its noise map, on CPU."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

import postraining.latent_jepa.thought_slot_one_head as fm6
from postraining.latent_jepa.thought_slot_one_head import SLOT, alignment, chosen_head, features, head_map, ridge


def _stats(x, y):
    return x.T @ x, x.T @ y


def test_ridge_recovers_a_linear_map_and_leaves_the_constant_free():
    torch.manual_seed(0)
    h = torch.randn(4000, 6)
    w = torch.randn(7, 3).double()
    x = features(h)
    out = ridge(*_stats(x, x @ w), 1e-6)
    assert torch.allclose(out, w, atol=1e-4)
    shifted = ridge(*_stats(x, x @ w + 5.0), 1e3)
    assert abs(float(shifted[-1].mean()) - float(w[-1].mean() + 5.0)) < .5


def test_held_alignment_finds_signal_and_reads_zero_without():
    torch.manual_seed(1)
    folds = [features(torch.randn(3000, 8)) for _ in range(4)]
    w = torch.zeros(9, 4).double()
    w[0, 0] = .3
    signal = [_stats(x, x @ w + torch.randn(len(x), 4).double()) for x in folds]
    noise = [_stats(x, torch.randn(len(x), 4).double()) for x in folds]
    _, _, found = chosen_head([s[0] for s in signal], [s[1] for s in signal], [0, 1, 2])
    _, _, empty = chosen_head([s[0] for s in noise], [s[1] for s in noise], [0, 1, 2])
    assert found > 10 * abs(empty) and found > 5


def test_alignment_is_scale_free():
    x = features(torch.randn(500, 3))
    xtx, xty = _stats(x, torch.randn(500, 2).double())
    w = torch.randn(4, 2).double()
    assert abs(alignment(w, xtx, xty) - alignment(7 * w, xtx, xty)) < 1e-9


def test_head_map_shifts_only_its_slot_by_x_w():
    w = torch.zeros(4, 2).double()
    w[0, 0] = 1.0
    states = [torch.tensor([[2.0, 0, 0], [-1.0, 0, 0]])]
    noise = head_map(w, states)
    mu, scale, eps = torch.zeros(2, 2), torch.ones(2, 1), torch.zeros(2, 2)
    outs = [noise("thought", mu, scale, eps) for _ in range(SLOT + 2)]
    assert torch.equal(outs[0], mu) and torch.equal(outs[SLOT + 1], mu)
    assert torch.allclose(outs[SLOT], torch.tensor([[2.0, 0], [-1.0, 0]]))
    assert torch.equal(noise("answer", mu, scale, eps), mu)


def test_chosen_head_has_the_requested_rms_over_its_fit_rows():
    torch.manual_seed(2)
    xs = [features(torch.randn(500, 5)) for _ in range(3)]
    stats = [_stats(x, torch.randn(500, 2).double() + x[:, :1]) for x in xs]
    w, _, _ = chosen_head([s[0] for s in stats], [s[1] for s in stats], [0, 1, 2], norm=8.0)
    shift = torch.cat(xs) @ w
    assert abs(float(shift.square().sum(-1).mean().sqrt()) - 8) < 1e-6


def test_fm6_opens_events_before_it_loads_the_model():
    tree = ast.parse(Path(fm6.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    source = ast.unparse(main)
    assert source.index("DiagnosticEvents(args.out") < source.index("load_pretrained(")
    assert "events.progress('chunk'" in source and "events.progress('table_read'" in source and "events.summary(summary)" in source
