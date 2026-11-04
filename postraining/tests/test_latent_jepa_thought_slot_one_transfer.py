"""FM5's slot placement and startup order, on CPU."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

import postraining.latent_jepa.thought_slot_one_transfer as fm5
from postraining.latent_jepa.thought_slot_one_transfer import SLOT, at_slot
from postraining.latent_jepa.tl0_probe import THINK


def test_at_slot_places_the_table_only_there():
    out = at_slot(torch.ones(3, 1, 4))
    assert out.shape == (3, THINK, 4)
    assert float(out[:, SLOT].sum()) == 12 and float(out.sum()) == 12


def test_fm5_opens_events_before_it_loads_the_model():
    tree = ast.parse(Path(fm5.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    source = ast.unparse(main)
    assert source.index("DiagnosticEvents(args.out") < source.index("load_pretrained(")
    assert "events.progress('chunk'" in source and "events.progress('table_read'" in source and "events.summary(summary)" in source
