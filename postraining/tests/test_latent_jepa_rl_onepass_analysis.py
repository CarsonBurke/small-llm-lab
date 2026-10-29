"""The one-pass RL analyzer's validity checks and paired contrasts on
synthetic run directories (no model runs)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analyze_latent_jepa_rl_onepass.py"
spec = importlib.util.spec_from_file_location("analyze_rl_onepass", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def write_run(root: Path, outcomes: dict[int, list[int]], gate=None, estimator="score"):
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"contract": {"prompt_plan": {"order_sha256": "x"},
                                                                 "critic_gate_pass": gate,
                                                                 "rl": {"estimator": estimator}}}))
    (root / "metrics.jsonl").write_text(json.dumps({"step": 10, "kind": "train", "reward": 0.2}) + "\n")
    for it, rewards in outcomes.items():
        with open(root / f"outcomes_dev_iter{it}.jsonl", "w") as f:
            for i, r in enumerate(rewards):
                f.write(json.dumps({"module": f"m{i % 2}", "question": f"q{i}", "target": "1",
                                    "answer": "1" if r else "2", "reward": float(r)}) + "\n")


def test_matched_contrasts_and_validity(tmp_path):
    initial = [0, 0, 1, 1, 0, 0, 1, 0]
    write_run(tmp_path / "s", {0: initial, 8: [0, 0, 1, 1, 0, 0, 1, 1], 12: [1, 0, 1, 1, 0, 0, 1, 1]})
    write_run(tmp_path / "p", {0: initial, 8: [1, 1, 1, 1, 0, 0, 1, 1]}, gate=False, estimator="expected")
    analyze.main(["--score", str(tmp_path / "s"), "--critic", str(tmp_path / "p"), "--out", str(tmp_path / "a"),
                  "--matched", "8", "--score-matched", "12", "--reps", "200"])
    report = json.loads((tmp_path / "a" / "analysis.json").read_text())
    assert report["validity"]["iteration0_identical"] and report["validity"]["plans_identical"]
    assert report["validity"]["critic_gate_pass"] is False and report["validity"]["critic_arm"] == "expected"
    assert report["endpoints"]["C_rollouts"]["mean_pp"] == pytest.approx(100 / 8)
    assert report["endpoints"]["C_iterations"]["mean_pp"] == pytest.approx(200 / 8)
    assert report["own_change_vs_initial"]["expected"]["8"]["mean_pp"] == pytest.approx(300 / 8)
    assert any((tmp_path / "a" / "tensorboard").glob("events.out.tfevents.*"))


def test_a_culled_critic_arm_enters_at_its_last_bench(tmp_path):
    initial = [0, 0, 1, 1]
    write_run(tmp_path / "s", {0: initial, 4: [0, 1, 1, 1], 6: [1, 1, 1, 1]})
    write_run(tmp_path / "p", {0: initial, 2: [0, 0, 0, 1], 4: [0, 0, 0, 0]}, gate=False, estimator="pathwise")
    analyze.main(["--score", str(tmp_path / "s"), "--critic", str(tmp_path / "p"), "--out", str(tmp_path / "a"),
                  "--matched", "8", "--score-matched", "6", "--reps", "50"])
    e = json.loads((tmp_path / "a" / "analysis.json").read_text())["endpoints"]
    assert e["C_rollouts"]["critic_iter"] == e["C_iterations"]["score_iter"] == 4
    assert e["C_rollouts"]["mean_pp"] == pytest.approx(-100) and e["C_iterations"]["mean_pp"] == pytest.approx(-75)


def test_score_variants_are_named_by_what_differs():
    assert analyze.arm_name({"rl": {"estimator": "score", "baseline": "group"}, "scale": 0.05}) == "score"
    assert analyze.arm_name({"rl": {"estimator": "score", "mask_score": True}, "scale": 0.05}) == "score_mask"
    assert analyze.arm_name({"rl": {"estimator": "score"}, "scale": 0.1}) == "score_s0.1"
    assert analyze.arm_name({"rl": {"estimator": "pathwise"}, "scale": 0.05}) == "pathwise"


def test_iteration0_mismatch_is_reported(tmp_path):
    write_run(tmp_path / "s", {0: [0, 1, 0, 1]})
    write_run(tmp_path / "p", {0: [1, 1, 0, 1]}, estimator="pathwise")
    analyze.main(["--score", str(tmp_path / "s"), "--critic", str(tmp_path / "p"), "--out", str(tmp_path / "a"),
                  "--reps", "50"])
    assert not json.loads((tmp_path / "a" / "analysis.json").read_text())["validity"]["iteration0_identical"]
