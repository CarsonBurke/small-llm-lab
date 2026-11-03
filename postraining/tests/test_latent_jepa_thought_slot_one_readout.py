"""FM7's row readouts and slot map, on CPU."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

import postraining.latent_jepa.thought_slot_one_readout as fm7
from postraining.latent_jepa.thought_slot_one_readout import SLOT, per_row, row_neighbours, slot_map


def test_per_row_sets_each_norm_and_keeps_zero():
    out = per_row(torch.tensor([[3.0, 4.0], [0.0, 0.0]]), 8.0)
    assert torch.allclose(out[0].norm(), torch.tensor(8.0)) and float(out[1].abs().sum()) == 0


def test_row_neighbours_reads_the_cluster_a_row_sits_in():
    torch.manual_seed(0)
    side = torch.arange(400) % 2
    bank = (2.0 * side[:, None] - 1) * torch.eye(6)[0] + .05 * torch.randn(400, 6)
    total = torch.stack([side.float(), 1 - side.float()], 1)
    rows = torch.stack([torch.eye(6)[0], -torch.eye(6)[0]]) + .3 * torch.randn(2, 6)
    out = row_neighbours(rows, bank, total, torch.ones(400), k=32)
    assert torch.allclose(out, torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_slot_map_shifts_only_its_slot():
    states = [torch.ones(2, 3)]
    noise = slot_map(lambda h: h[:, :2] * 2, states)
    mu, scale, eps = torch.zeros(2, 2), torch.ones(2, 1), torch.zeros(2, 2)
    outs = [noise("thought", mu, scale, eps) for _ in range(SLOT + 2)]
    assert torch.equal(outs[0], mu) and torch.equal(outs[SLOT + 1], mu)
    assert torch.allclose(outs[SLOT], torch.full((2, 2), 2.0))


def test_fm7_opens_events_before_it_loads_the_model():
    tree = ast.parse(Path(fm7.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    source = ast.unparse(main)
    assert source.index("DiagnosticEvents(args.out") < source.index("load_pretrained(")
    assert "events.progress('chunk'" in source and "events.progress('table_read'" in source and "events.summary(summary)" in source


def test_scaled_head_has_the_requested_rms():
    from postraining.latent_jepa.thought_slot_one_readout import features, scaled
    x = features(torch.randn(300, 4))
    w = torch.randn(5, 3).double()
    out = x @ scaled(w, x.T @ x, 8.0)
    assert abs(float(out.square().sum(-1).mean().sqrt()) - 8) < 1e-9
