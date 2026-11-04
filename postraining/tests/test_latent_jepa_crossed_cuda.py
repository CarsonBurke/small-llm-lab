"""``rl.py --thought-baseline crossed`` end to end on CUDA, against the same run with MaxRL's level
(a tiny model; a contract test, not evidence): both collect one pool, so the first iteration's reward
and answer coefficients match, and only the thought coefficient differs."""

from __future__ import annotations

import json

import pytest
import torch

from postraining.tests.test_latent_jepa_unfreeze_cuda import parent  # noqa: F401 (the fixture)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the trainer runs on CUDA")


def run(path, run_dir, *extra):
    from postraining.latent_jepa.rl import main as rl_main

    rl_main(["--run-dir", str(run_dir), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
             "--surrogate", "clipped", "--no-kl-control", "--reward", "marginal", "--objective", "maxrl",
             "--baseline", "group", "--think-slots", "2", "--train-encoder", "--train-decoder", "--optimizer", "normuon",
             "--prompts", "4", "--group", "4", "--plan-size", "24", "--iters", "2", "--bench-every", "2",
             "--bench-samples", "4", "--outcome-per-module", "2", "--rollout-sample-every", "2", "--cull-drop", "1.0",
             *extra])
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").open()]
    return rows, json.loads((run_dir / "manifest.json").read_text())["contract"]


def first(rows, key):
    return next(r[key] for r in rows if key in r)


def test_crossed_run_shares_the_first_pool_and_changes_only_the_thought_coefficient(parent, tmp_path):  # noqa: F811
    path, _ = parent
    control, _ = run(path, tmp_path / "level")
    crossed, contract = run(path, tmp_path / "crossed", "--thought-baseline", "crossed")
    assert contract["rl"]["thought_baseline"] == "crossed"
    assert first(crossed, "reward/expected_exact_accuracy") == first(control, "reward/expected_exact_accuracy")
    assert first(crossed, "maxrl/answer_coef_rms") == pytest.approx(first(control, "maxrl/actor_coef_rms"), rel=1e-5)
    assert first(crossed, "crossed/q_minus_baseline_sq") >= 0
    assert first(crossed, "maxrl/thought_coef_rms") != first(crossed, "maxrl/answer_coef_rms")
