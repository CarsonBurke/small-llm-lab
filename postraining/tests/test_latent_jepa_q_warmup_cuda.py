"""``--q-warmup-seconds`` end to end on CUDA (the tiny prototype-anchor
parent of ``test_latent_jepa_unfreeze_cuda``; a contract test, not
evidence): during the critic-only warmup the actor, its BatchNorm buffers,
the std head and the decoder stay at the parent exactly and the actor's
optimizers take no step, while the critic and its optimizers train and carry
into the joint phase; the warmup and joint pools walk one one-pass cursor
with no prompt drawn twice; the transition writes its checkpoint and
metadata; and a run interrupted inside the warmup and inside the joint phase
resumes to the uninterrupted run's state. The wall clock is a fake one
(every ``perf_counter`` read advances one second), so a warmup's update
count is deterministic."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from postraining.latent_jepa import rl as R
from postraining.latent_jepa.policy import ThoughtStd
from postraining.latent_jepa.runs import Run
from postraining.latent_jepa.text import Episodes
from postraining.tests.test_latent_jepa_unfreeze_cuda import Interrupted, parent, rows  # noqa: F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RL runs on CUDA")

PROMPTS, GROUP, ITERS = 3, 4, 4  # 8 batches of 3: 24 of the 27 eligible fake-corpus questions
# Each warmup update reads the clock three times (start, collect, end): two fake seconds per update, so a
# 7-second budget runs 4 updates (the budget is checked before each update) and ends at 8 seconds.
BUDGET, UPDATES = 7.0, 4


class FakeTime:
    """``time`` for ``rl``: each ``perf_counter`` read advances one second; ``process_time`` reads without advancing."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self) -> float:
        self.now += 1.0
        return self.now

    def process_time(self) -> float:
        return self.now


def run(parent_path, run_dir, *flags):
    """The 15416 recipe (the default with --q-credit action_value) at a tiny scale, with the warmup."""
    R.main(["--run-dir", str(run_dir), "--pretrain", str(parent_path), "--arm", "latent", "--estimator", "score",
            "--q-credit", "action_value", "--q-warmup-seconds", str(BUDGET), "--think-slots", "2",
            "--iters", str(ITERS), "--prompts", str(PROMPTS), "--group", str(GROUP),
            "--plan-size", str(PROMPTS * (UPDATES + ITERS)), "--bench-every", "2", "--bench-samples", "4",
            "--outcome-per-module", "2", "--rollout-sample-every", "2", "--cull-drop", "1.0", *flags])


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(R, "time", FakeTime())


def train_selections(monkeypatch) -> list[list[int]]:
    """Record the train-pool indices every rollout batch selects: the
    selections ``rl.main``'s ``collect`` makes (benches and the environment
    select elsewhere)."""
    calls, select = [], Episodes.select

    def recording(self, indices):
        if sys._getframe(1).f_code is collect_code:
            calls.append(np.asarray(indices).tolist())
        return select(self, indices)

    collect_code = next(c for c in R.main.__code__.co_consts if getattr(c, "co_name", None) == "collect")

    monkeypatch.setattr(Episodes, "select", recording)
    return calls


def test_warmup_trains_only_the_critic_then_continues_the_cursor(parent, tmp_path, clock, monkeypatch):
    path, initial = parent
    calls = train_selections(monkeypatch)
    run(path, tmp_path / "run")
    out = tmp_path / "run"
    contract = json.loads((out / "manifest.json").read_text())["contract"]
    assert contract["value"]["warmup"]["schema"] == R.Q_WARMUP_SCHEMA
    assert contract["value"]["warmup"]["seconds"] == BUDGET and contract["value"]["credit"] == R.Q_CREDIT["action_value"]

    meta = json.loads((out / "q_warmup.json").read_text())
    assert meta["updates"] == meta["batches"] == UPDATES and meta["seconds"] == 2.0 * UPDATES
    assert meta["prompts"] == meta["unique_prompts"] == meta["joint_first_plan_position"] == UPDATES * PROMPTS
    assert meta["actor_optimizer_steps"] == 0 and meta["critic_head_adam_steps"] == UPDATES

    # The transition: actor (BatchNorm buffers included), std head and decoder are the parent's exactly.
    transition = torch.load(out / "transition.pt", map_location="cpu", weights_only=False)
    assert R.sha256_file(out / "transition.pt") == meta["transition_sha256"]
    assert transition["iter"] == 0 and transition["warmup"]["done"]
    for name, value in transition["actor"].items():
        assert torch.equal(value, initial[name].cpu()), name
    assert any(".running_" in name for name in transition["actor"])
    latent, dim = transition["thought_std"]["head.weight"].shape
    fresh = ThoughtStd(dim, latent, 0.1).state_dict()
    for name, value in transition["thought_std"].items():
        assert torch.equal(value, fresh[name]), name
    assert torch.equal(transition["decoder"]["prototypes"], initial["prototypes"].cpu())
    # The actor's optimizers never stepped; the critic's did, once per warmup update.
    assert transition["actor_opt"]["state"] == {} and transition["matrix_opt"]["state"] == {}
    assert {int(s["step"]) for s in transition["value_opt"]["state"].values()} == {UPDATES}
    assert transition["value_matrix_opt"]["state"]
    assert transition["value"]["head.weight"].abs().sum() > 0
    moved = [n for n, v in transition["value"].items() if n.startswith("backbone.")
             and not torch.equal(v, initial[n.removeprefix("backbone.")].cpu())]
    assert moved and not any(".running_" in n for n in moved)  # the critic's BatchNorm stays in eval mode too

    metrics = rows(out)
    warm = [r for r in metrics if r["kind"] == "q_warmup"]
    train = [r for r in metrics if r["kind"] == "train"]
    assert [r["step"] for r in warm] == list(range(1, UPDATES + 1))
    assert all("q/loss" in r and "q/mse_heldout" in r and "reward/expected_exact_accuracy" in r for r in warm)
    # The critic's momentum warmup counts its own updates; the actor's NorMuon starts fresh at the joint phase.
    assert [r["optim/q_matrix_momentum"] for r in warm[:2]] == pytest.approx([0.85, 0.85 + 0.1 / 300])
    assert [r["optim/matrix_momentum"] for r in train[:2]] == pytest.approx([0.85, 0.85 + 0.1 / 300])
    # The served critic is the warmed one from the first joint pool on (a fresh head serves exactly c = Q = 0).
    assert train[0]["q/action_term_rms"] > 0 and train[0]["grad/q_backbone"] > 0
    assert [r["step"] for r in metrics if r["kind"] == "bench"] == [0, 2, 4, 4]  # dev 0, 2, 4; sealed 4

    # One cursor: the warmup's batches, then the joint iterations', in plan order and never repeated.
    assert len(calls) == UPDATES + ITERS and all(len(c) == PROMPTS for c in calls)
    drawn = [i for c in calls for i in c]
    assert len(set(drawn)) == len(drawn)
    final = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    assert final["iter"] == ITERS
    latest = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    assert {int(s["step"]) for s in latest["value_opt"]["state"].values()} == {UPDATES + ITERS}
    assert {int(s["step"]) for s in latest["actor_opt"]["state"].values()} == {ITERS}


def test_without_warmup_the_cursor_and_contract_are_unchanged(parent, tmp_path, monkeypatch):
    """--q-warmup-seconds 0 (the default): no warmup key in the contract, no
    warmup rows or transition, and iteration i takes plan batch i."""
    path, _ = parent
    calls = train_selections(monkeypatch)
    R.main(["--run-dir", str(tmp_path / "run"), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
            "--think-slots", "2", "--iters", "2", "--prompts", str(PROMPTS), "--group", str(GROUP),
            "--plan-size", str(2 * PROMPTS), "--bench-every", "2", "--bench-samples", "4",
            "--outcome-per-module", "2", "--cull-drop", "1.0"])
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert "warmup" not in contract["value"]
    assert not (tmp_path / "run" / "transition.pt").exists() and not (tmp_path / "run" / "q_warmup.json").exists()
    assert not any(r["kind"] == "q_warmup" for r in rows(tmp_path / "run"))
    assert len(calls) == 2 and len({i for c in calls for i in c}) == 2 * PROMPTS


@pytest.mark.parametrize("stop", [("q_warmup", 2), ("joint", 2)])
def test_interrupted_warmup_run_resumes_to_the_same_state(parent, tmp_path, monkeypatch, stop):
    path, _ = parent
    monkeypatch.setattr(R, "WARMUP_SAVE_EVERY", 2)
    monkeypatch.setattr(R, "time", FakeTime())
    run(path, tmp_path / "whole")
    save = Run.save

    def save_then_stop(self, payload, name):
        out = save(self, payload, name)
        phase = "q_warmup" if not payload["warmup"]["done"] else "joint"
        at = payload["warmup"]["updates"] if phase == "q_warmup" else payload["iter"]
        if name == "latest.pt" and (phase, at) == stop:
            raise Interrupted
        return out

    monkeypatch.setattr(Run, "save", save_then_stop)
    monkeypatch.setattr(R, "time", FakeTime())
    with pytest.raises(Interrupted):
        run(path, tmp_path / "split")
    monkeypatch.setattr(Run, "save", save)
    # The resumed process's clock restarts; the warmup's spent seconds come from the checkpoint.
    monkeypatch.setattr(R, "time", FakeTime())
    run(path, tmp_path / "split")
    whole, split = (torch.load(tmp_path / d / "final.pt", map_location="cpu", weights_only=False)
                    for d in ("whole", "split"))
    for key in ("model", "thought_std", "decoder", "value"):
        for name, value in whole[key].items():
            torch.testing.assert_close(split[key][name], value, rtol=0, atol=1e-6, msg=f"{key}.{name}")
    meta = [json.loads((tmp_path / d / "q_warmup.json").read_text()) for d in ("whole", "split")]
    assert meta[0]["updates"] == meta[1]["updates"] == UPDATES and meta[0]["seconds"] == meta[1]["seconds"]
    # The resumed run's telemetry: every warmup update and every iteration logged exactly once.
    metrics = rows(tmp_path / "split")
    assert [r["step"] for r in metrics if r["kind"] == "q_warmup"] == list(range(1, UPDATES + 1))
    assert [r["step"] for r in metrics if r["kind"] == "train"] == list(range(1, ITERS + 1))
    assert [r["step"] for r in metrics if r["kind"] == "bench"] == [0, 2, 4, 4]


def test_warmup_stops_where_the_plan_must_leave_the_joint_iterations(parent, tmp_path, clock):
    """A budget the plan cannot fill ends the warmup at the batch that leaves
    the explicit --iters' batches, and the metadata says so."""
    path, _ = parent
    R.main(["--run-dir", str(tmp_path / "run"), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
            "--q-credit", "action_value", "--q-warmup-seconds", "1000", "--think-slots", "2", "--iters", "2",
            "--prompts", str(PROMPTS), "--group", str(GROUP), "--plan-size", str(5 * PROMPTS), "--bench-every", "2",
            "--bench-samples", "4", "--outcome-per-module", "2", "--cull-drop", "1.0"])
    meta = json.loads((tmp_path / "run" / "q_warmup.json").read_text())
    assert meta["updates"] == 3 and meta["plan_limited"] and meta["seconds"] < 1000
    assert torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)["iter"] == 2


def test_stein_target_regresses_u_on_the_exact_derivatives(parent, tmp_path, clock):
    """--q-target stein through the warmup and the joint phase: the contract
    records the regression, every critic step reads derivatives whose replay
    reproduces its rollout, the policy stays frozen through the warmup, and
    the critic's alignment with d is logged before each of its steps."""
    path, initial = parent
    out = tmp_path / "run"
    run(path, out, "--q-target", "stein")
    contract = json.loads((out / "manifest.json").read_text())["contract"]
    assert contract["value"]["regression"]["target"] == "stein"
    assert contract["value"]["regression"]["replay_tolerance"] == R.REPLAY_TOLERANCE
    transition = torch.load(out / "transition.pt", map_location="cpu", weights_only=False)
    for name, value in transition["actor"].items():
        assert torch.equal(value, initial[name].cpu()), name
    metrics = rows(out)
    critic_rows = [r for r in metrics if r["kind"] in ("q_warmup", "train")]
    assert {r["kind"] for r in critic_rows} == {"q_warmup", "train"}
    for r in critic_rows:
        assert all(r[f"stein/{k}"] <= tol for k, tol in R.REPLAY_TOLERANCE.items()), r
        assert r["stein/d_sq"] > 0 and "stein/gain_think" in r and "stein/first_ustar_sq" in r
        assert r["perf/stein_seconds"] > 0
    # A fresh zero head: u = 0 at the first step, so its gain and alignment are 0 there.
    first = critic_rows[0]
    assert first["stein/u_sq"] == 0 and first["stein/gain"] == 0
    assert any(r["stein/u_sq"] > 0 for r in critic_rows[1:])


def test_failed_transition_gate_stops_before_the_joint_phase_and_on_resume(parent, tmp_path, clock):
    path, _ = parent
    out = tmp_path / "run"
    flags = ("--q-target", "stein", "--q-gate", "--q-gate-window", "2", "--q-gate-cos", "2")  # cos > 2: impossible
    with pytest.raises(SystemExit, match="transition gate failed"):
        run(path, out, *flags)
    meta = json.loads((out / "q_warmup.json").read_text())
    assert meta["gate"]["passed"] is False and "cos" in meta["gate"]["reason"].split(", ") and "gate_stats" not in meta
    contract = json.loads((out / "manifest.json").read_text())["contract"]
    assert contract["value"]["warmup"]["gate"] == {"schema": R.Q_GATE_SCHEMA, "window": 2, "z": 2.0, "cos": 2.0}
    assert not [r for r in rows(out) if r["kind"] == "train"] and not (out / "final.pt").exists()
    with pytest.raises(SystemExit, match="transition gate failed"):
        run(path, out, *flags)  # the resume refuses too
    assert not [r for r in rows(out) if r["kind"] == "train"]


def test_passed_transition_gate_runs_the_joint_phase(parent, tmp_path, clock):
    path, _ = parent
    out = tmp_path / "run"
    run(path, out, "--q-target", "stein", "--q-gate", "--q-gate-window", "2", "--q-gate-z", "-1e9",
        "--q-gate-cos", "-2")
    assert json.loads((out / "q_warmup.json").read_text())["gate"]["passed"] is True
    assert len([r for r in rows(out) if r["kind"] == "train"]) == ITERS
