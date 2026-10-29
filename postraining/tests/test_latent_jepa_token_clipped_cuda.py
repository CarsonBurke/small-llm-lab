"""``rl.main`` end to end on CUDA for the token arm under ``--surrogate
clipped --no-kl-control`` (a tiny token LM on a synthetic corpus; a
contract test, not evidence): one step per pool at the fixed
``--actor-lr``, ratios exactly 1 before the step, the KL and its per-action
spread logged as diagnostics, the body moved, and the contract recorded."""

from __future__ import annotations

import json
import os

import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.tests.test_latent_jepa_text import fake_corpus

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RL runs on CUDA")


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """A briefly pretrained token LM on a mod-3 corpus, so its sampled
    answers sometimes parse and RL groups can mix rewards."""
    from postraining.latent_jepa.pretrain import main

    root = tmp_path_factory.mktemp("data")
    deterministic, workspace = torch.are_deterministic_algorithms_enabled(), os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        main(["--run-dir", str(root / "pre"), "--arm", "token", "--data", "text",
              "--corpus-dir", str(fake_corpus(root / "c", modulus=3)), "--dm-fraction", "0.8", "--optimizer", "adamw",
              "--lr", "3e-3", "--steps", "400", "--warmup", "50", "--batch", "64", "--log-every", "100",
              "--val-every", "400", "--val-rows", "16", "--bench-every", "400", "--vocab", str(V.VOCAB),
              "--pad-id", str(V.PAD), "--dim", "32", "--heads", "2", "--token-layers", "2", "--max-len", "64"])
    finally:  # pretraining's deterministic mode is process-global
        torch.use_deterministic_algorithms(deterministic)
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    path = root / "pre" / "final.pt"
    return path, torch.load(path, map_location="cpu", weights_only=False)["model"]


@pytest.mark.parametrize("slots", [0, 2])
def test_token_clipped_run_without_kl_control_keeps_its_learning_rate(parent, tmp_path, slots):
    from postraining.latent_jepa.rl import main

    path, initial = parent
    run = tmp_path / "run"
    main(["--run-dir", str(run), "--pretrain", str(path), "--arm", "token", "--estimator", "score",
          "--temperature", "1.0", "--think-slots", str(slots), "--iters", "4", "--prompts", "4", "--group", "4",
          "--plan-size", "16", "--bench-every", "2", "--bench-samples", "4", "--outcome-per-module", "2",
          "--rollout-sample-every", "2", "--cull-drop", "1.0",
          "--surrogate", "clipped", "--no-kl-control", "--actor-lr", "3e-3"])
    contract = json.loads((run / "manifest.json").read_text())["contract"]
    rl = contract["rl"]
    assert (rl["surrogate"], rl["kl_control"], rl["clip_low"], rl["clip_high"], rl["actor_lr"]) == (
        "clipped", False, 0.20, 0.28, 3e-3)
    assert rl["target_kl"] is None and rl["kl_stop"] is None and rl["retries"] is None
    # The ordinary invocation trains MaxRL (Algorithm 1 exactly on the token arm's binary rewards).
    assert rl["objective"] == "maxrl"
    assert contract["policy"] == {"schema": "categorical_temperature/v1", "temperature": 1.0}
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["kind"] == "train"]
    assert len(train) == 4 and all("maxrl/actor_coef_rms" in r for r in train)
    assert all(r["optim/lr"] == 3e-3 and r["trust/epochs"] == 1 and r["trust/retries"] == 0
               and r["trust/undone"] == 0 for r in train)
    # A fresh batch: every first-epoch ratio is exactly 1, so the clip cannot bind the step.
    assert all(abs(r["ratio/pre_update_max"] - 1) < 1e-4 and abs(r["ratio/pre_update_min"] - 1) < 1e-4
               and r["clip/pre_update_fraction"] == 0 for r in train)
    assert all(r["kl/post_update_action_p50"] <= r["kl/post_update_action_p99"] <= r["kl/post_update_action_max"]
               and r["kl/post_update_action_max"] >= r["kl/post_update_token_pre_step"] for r in train)
    if slots:  # where the step went: the thinking tokens and the answer
        assert all(r["kl/post_update_think_pre_step"] >= 0 and r["kl/post_update_answer_pre_step"] >= 0
                   and "behavior/answer_flip_fraction" in r for r in train)
    mixed = [r for r in train if r["reward/mixed_group_fraction"] > 0]
    assert mixed and all(r["kl/post_update_token_pre_step"] > 0 and r["kl/post_update_k3"] > 0 for r in mixed)
    final = torch.load(run / "final.pt", map_location="cpu", weights_only=False)
    assert any(not torch.equal(value, initial[name].cpu()) for name, value in final["model"].items())
