"""The matched-prompt transcript report reads saved outcomes only and counts
fixed / broken prompts against a parent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import report_latent_jepa_rl_transcripts as report  # noqa: E402


def write(run: Path, it: int, rows):
    run.mkdir(parents=True, exist_ok=True)
    with open(run / f"outcomes_dev_iter{it}.jsonl", "w") as f:
        for module, q, target, answer in rows:
            f.write(json.dumps({"module": module, "question": q, "target": target, "answer": answer,
                                "reward": float(answer == target)}) + "\n")


PANEL = [("a__x", "1+1", "2"), ("a__x", "2+2", "4"), ("b__y", "3*3", "9"), ("b__y", "1|2", "3")]


def test_fixed_and_broken_against_the_parent(tmp_path):
    run = tmp_path / "run"
    write(run, 0, [(*p, a) for p, a in zip(PANEL, ["2", "5", "9", None])])
    write(run, 10, [(*p, a) for p, a in zip(PANEL, ["2", "4", "8", "3"])])
    out = tmp_path / "out"
    report.main(["--arm", f"parent={run}:0", "--arm", f"final={run}:10", "--parent", "final=parent",
                 "--per-module", "1", "--out", str(out)])
    summary = json.loads((out / "transcripts_summary.json").read_text())
    final = summary["arms"]["final"]
    assert (final["fixed"], final["broken"], final["parent_wrong"], final["parent_right"]) == (2, 1, 2, 2)
    assert summary["arms"]["parent"]["no_answer"] == 0.25
    text = (out / "transcripts.md").read_text()
    assert "1\\|2" in text and "∅ (no answer)" in text and "✓ `4`" in text


def test_panels_must_match(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, 0, [(*p, None) for p in PANEL])
    write(b, 0, [(*p, None) for p in PANEL[::-1]])
    with pytest.raises(SystemExit):
        report.main(["--arm", f"x={a}:0", "--arm", f"y={b}:0", "--out", str(tmp_path / "o")])
