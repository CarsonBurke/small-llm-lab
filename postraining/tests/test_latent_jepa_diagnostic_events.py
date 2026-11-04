"""Diagnostic events read back from disk from startup to summary, on CPU, with no model."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import postraining.latent_jepa.thought_early_transfer as fm4
from postraining.latent_jepa.diagnostic_events import DiagnosticEvents


def test_startup_progress_and_summary_read_back(tmp_path):
    events = DiagnosticEvents(tmp_path, "readback")
    started = EventAccumulator(str(tmp_path))
    started.Reload()
    assert "progress/started" in started.Tags()["scalars"]
    events.progress("chunk", 40, 12.0, 240)
    events.summary({"instrument": [.01, .005, .02], "name": "skipped"})
    done = EventAccumulator(str(tmp_path))
    done.Reload()
    tags = done.Tags()["scalars"]
    assert done.Scalars("progress/chunk_fraction")[-1].value == pytest.approx(40 / 240)
    assert {"results/instrument/0", "results/instrument/2", "job/summary_available"} <= set(tags)
    assert not any("name" in tag for tag in tags)


def test_fm4_opens_events_before_it_loads_the_model():
    tree = ast.parse(Path(fm4.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    source = ast.unparse(main)
    assert source.index("DiagnosticEvents(args.out") < source.index("load_pretrained(")
    assert "events.progress('chunk'" in source and "events.progress('read'" in source and "events.summary(summary)" in source
