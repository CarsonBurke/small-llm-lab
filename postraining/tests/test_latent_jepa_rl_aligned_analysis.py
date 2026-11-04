"""The main-aligned RL analyzer's validity checks, paired contrasts and
fail-closed telemetry on synthetic run directories (no model runs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import analyze_latent_jepa_rl_aligned as analyze


def outcome_rows(det: list[int], draws: list[list[int]] | None = None) -> list[dict]:
    draws = draws or [[r, 0] for r in det]
    return [{"module": f"m{i % 2}", "question": f"q{i}", "target": "1", "answer": "1" if r else "2",
             "reward": float(r), "sampled_answers": ["1" if d else "2" for d in ds],
             "sampled_rewards": [float(d) for d in ds]} for i, (r, ds) in enumerate(zip(det, draws))]


def write_outcomes(root: Path, it: int, rows: list[dict]):
    with open(root / f"outcomes_dev_iter{it}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_run(root: Path, arm: str, outcomes: dict[int, list[dict]], drop: str | None = None, cull=None, plan="x"):
    root.mkdir()
    policy = {"schema": analyze.POLICY_SCHEMAS[arm]}
    (root / "manifest.json").write_text(json.dumps({"contract": {
        "arm": arm, "policy": policy, "rollout": {"schema": analyze.ROLLOUT_SCHEMA, "group": 16},
        "bench": {"samples": 8}, "rl": {"estimator": "score", "iters": 8},
        "prompt_plan": {"order_sha256": plan}}}))
    tags = {k: 0.5 for k in analyze.TELEMETRY["both"] + analyze.TELEMETRY[arm]}
    with open(root / "metrics.jsonl", "w") as f:
        for step in range(1, 9):
            row = {"step": step, "kind": "train", **tags, "perf/pool_trajectories": 16.0,
                   "perf/train_seconds": float(step)}
            if drop and step == 3:
                del row[drop]
            f.write(json.dumps(row) + "\n")
        if cull:
            f.write(json.dumps({"step": 8, "kind": "cull", "guard/culled": 1.0, **cull}) + "\n")
    for it, rows in outcomes.items():
        write_outcomes(root, it, rows)


def reference(root: Path, rows: list[dict]):
    root.mkdir()
    write_outcomes(root, 0, [{k: r[k] for k in ("module", "question", "target", "answer", "reward")} for r in rows])


def test_paired_changes_validity_and_stop(tmp_path):
    initial = outcome_rows([0, 0, 1, 1, 0, 0, 1, 0])
    later = outcome_rows([1, 1, 1, 1, 0, 0, 0, 0], [[1, 1]] * 4 + [[0, 0]] * 4)
    write_run(tmp_path / "l", "latent", {0: initial, 8: later}, cull={"guard/std_ratio": 4.5})
    write_run(tmp_path / "t", "token", {0: initial, 8: initial})
    reference(tmp_path / "r", initial)
    analyze.main(["--latent", str(tmp_path / "l"), "--latent-reference", str(tmp_path / "r"),
                  "--token", str(tmp_path / "t"), "--token-reference", str(tmp_path / "r"),
                  "--out", str(tmp_path / "a"), "--reps", "200"])
    report = json.loads((tmp_path / "a" / "analysis.json").read_text())
    latent, token = report["arms"]["latent"], report["arms"]["token"]
    assert report["plans_identical"] and latent["validity"]["iteration0_equals_reference"]
    change = latent["benches"]["8"]["deterministic_change"]
    assert change["mean_pp"] == pytest.approx(100 * (1 / 8)) and (change["improved"], change["worsened"]) == (2, 1)
    # Initial draws [r, 0]: avg = r / 2, maj = r / 2 (a 1-1 tie), pass = r.
    assert latent["benches"]["8"]["sampled_avg_change"]["mean_pp"] == pytest.approx(100 * (4 / 8 - 3 / 16))
    assert latent["benches"]["8"]["sampled_maj_change"]["mean_pp"] == pytest.approx(100 * (4 / 8 - 3 / 16))
    assert latent["benches"]["8"]["sampled_pass_change"]["mean_pp"] == pytest.approx(100 * (4 / 8 - 3 / 8))
    assert latent["stop"]["reason"] == "std_band" and token["stop"] is None
    assert latent["exposure"] == {"iterations": 8, "trajectories": 128, "train_seconds": 8.0}
    assert (tmp_path / "a" / "tensorboard" / "latent").is_dir() and (tmp_path / "a" / "tensorboard" / "token").is_dir()


def test_invalid_unfinished_or_incomplete_runs_fail_closed(tmp_path):
    initial = outcome_rows([0, 1])
    write_run(tmp_path / "l", "latent", {0: initial, 8: initial}, drop="trust/scale_kl_share")
    write_run(tmp_path / "t", "token", {0: initial, 8: initial})
    write_run(tmp_path / "u", "token", {0: initial})  # still running
    write_run(tmp_path / "p", "token", {0: initial, 8: initial}, plan="y")
    reference(tmp_path / "r", initial)
    reference(tmp_path / "other", outcome_rows([1, 1]))

    def run(latent="l", token="t", ref="r"):
        analyze.main(["--latent", str(tmp_path / latent), "--latent-reference", str(tmp_path / "r"), "--token",
                      str(tmp_path / token), "--token-reference", str(tmp_path / ref), "--out", str(tmp_path / "a")])

    with pytest.raises(SystemExit, match="trust/scale_kl_share missing"):
        run()
    with pytest.raises(SystemExit, match="not an aligned latent run"):
        run(latent="t")
    for token, ref, match in (("t", "other", "differ from the reference"), ("u", "r", "neither finished"),
                              ("p", "r", "plans differ")):
        tags = tmp_path / "l2"
        if not tags.exists():
            write_run(tags, "latent", {0: initial, 8: initial})
        with pytest.raises(SystemExit, match=match):
            run(latent="l2", token=token, ref=ref)
