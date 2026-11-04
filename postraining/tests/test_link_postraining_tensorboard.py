"""The TensorBoard relinker on a synthetic checkout (no model runs)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "link_postraining_tensorboard.py"
spec = importlib.util.spec_from_file_location("link_postraining_tensorboard", SCRIPT)
relink = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relink)


def test_links_misrouted_events_in_place_idempotently_and_follows_appends(tmp_path):
    runs, tb = tmp_path / "postraining" / "runs", tmp_path / "tb_logs"
    (tb / "a" / "sub").mkdir(parents=True)
    (tb / "a" / "events.out.tfevents.1").write_bytes(b"x")
    (tb / "a" / "sub" / "events.out.tfevents.2").write_bytes(b"y")
    (tb / "pretrain_only").mkdir()
    (tb / "pretrain_only" / "events.out.tfevents.3").write_bytes(b"z")
    (runs / "a").mkdir(parents=True)
    (runs / "a" / "manifest.json").write_text(json.dumps({"tensorboard": str(tb / "a")}))
    (runs / "own").mkdir()
    (runs / "own" / "manifest.json").write_text(json.dumps({"tensorboard": str(runs / "own" / "tensorboard")}))
    relink.main(["--root", str(tmp_path)])
    linked = runs / "a" / "tensorboard"
    assert os.path.samefile(linked / "events.out.tfevents.1", tb / "a" / "events.out.tfevents.1")
    assert os.path.samefile(linked / "sub" / "events.out.tfevents.2", tb / "a" / "sub" / "events.out.tfevents.2")
    assert not (runs / "own" / "tensorboard").exists() and not (runs / "pretrain_only").exists()
    assert (tb / "a" / "events.out.tfevents.1").exists()  # nothing moved
    with open(tb / "a" / "events.out.tfevents.1", "ab") as f:  # an active writer's appends show in both
        f.write(b"more")
    assert (linked / "events.out.tfevents.1").read_bytes() == b"xmore"
    relink.main(["--root", str(tmp_path)])  # idempotent
    (linked / "events.out.tfevents.1").unlink()
    (linked / "events.out.tfevents.1").write_bytes(b"other")
    with pytest.raises(SystemExit):
        relink.main(["--root", str(tmp_path)])
