"""The continuous-thought analysis reads a thought_eval run's panel outcomes
and reports paired contrasts; it refuses a mismatched panel."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.analyze_latent_jepa_thought import SCHEMA, main

SLOTS = [0, 2, 8]


def fake_eval(root, rng, shift=None):
    root.mkdir()
    checkpoints = {"parent": {"token": {}}, "none": {"token": {}}, "pause": {"token": {"slot_id": 7}},
                   "carry": {"token": {"slot_id": 7, "thought": "carry"}}}
    (root / "manifest.json").write_text(json.dumps({"contract": {"schema": SCHEMA, "slots": SLOTS,
                                                                 "checkpoints": checkpoints}}))
    modules = [f"m{i % 3}" for i in range(60)]
    names = [f"{label}_k{k}" for label in checkpoints for k in SLOTS]
    names += [f"carry_k8_{a}" for a in ("zero", "mean", "foreign")]
    with open(root / "metrics.jsonl", "w") as metrics:
        for name in names:
            p = 0.6 if name == "carry_k8" else 0.4
            with open(root / f"outcomes_{name}.jsonl", "w") as f:
                for i, m in enumerate(modules):
                    q = f"q{i}" if name != shift else f"other{i}"
                    f.write(json.dumps({"module": m, "question": q, "target": "1", "answer": "1",
                                        "reward": float(rng.random() < p)}) + "\n")
            tags = {"chain/successive_cosine_k1": 0.5} if name == "carry_k8" else {}
            metrics.write(json.dumps({"step": int(name.split("_k")[1][:1]), "kind": name, **tags}) + "\n")
    return root


def fake_pretrain(root):
    root.mkdir()
    rows = [{"step": 10, "kind": "train", "loss": 1.0, "carry_norm": 2.0},
            {"step": 10, "kind": "paired", "bpb": 1.5, "bpb_dm_answer": 0.9}]
    (root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def test_reports_the_endpoint_and_every_contrast(tmp_path):
    run = fake_eval(tmp_path / "eval", np.random.default_rng(0))
    pre = fake_pretrain(tmp_path / "carry")
    main(["--eval", str(run), "--pretrain", f"carry={pre}", "--reps", "200", "--out", str(tmp_path / "out")])
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["endpoint"]["a"] == "carry_k8" and report["endpoint"]["n"] == 60
    assert report["endpoint"]["ci95_pp"][0] <= report["endpoint"]["mean_pp"] <= report["endpoint"]["ci95_pp"][1]
    assert [c["b"] for c in report["ablations"]["carry"]] == ["carry_k8"] * 3
    assert "pause" not in report["ablations"] and set(report["slot_curves"]) == {"none", "pause", "carry"}
    assert report["pretrain"]["carry"]["paired/bpb_dm_answer"] == 0.9
    assert report["chain"] == {"carry_k8": {"chain/successive_cosine_k1": 0.5}}
    assert "## Endpoint" in (tmp_path / "out" / "report.md").read_text()


def test_refuses_a_different_panel(tmp_path):
    run = fake_eval(tmp_path / "eval", np.random.default_rng(0), shift="pause_k8")
    with pytest.raises(SystemExit, match="different panel"):
        main(["--eval", str(run), "--reps", "50", "--out", str(tmp_path / "out")])
