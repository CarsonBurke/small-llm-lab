"""``rl.main`` end to end on CUDA under ``--train-encoder`` and
``--train-decoder`` (a tiny prototype-anchor model on a synthetic corpus;
a contract test, not evidence): the trained group moves and the frozen one
does not, the telemetry shows its gradient, displacement and KL, the
checkpoints carry it, and an interrupted run resumes to the uninterrupted
run's final state.

The update contract runs without thinking slots: the slot-free parent
answers there (mixed groups), while two untrained slots break this tiny
model's argmax answers (all-zero rewards, so nothing moves; MLQ 15363);
under the marginal reward (the default recipe's, run end to end with its
8 slots) E[R | z] > 0 at temperature 1, so every pool moves. The
thinking path's gradients, KL and one-step moves are tested exactly, with
fixed advantages, in ``test_latent_jepa_unfreeze_rl.py``; here it runs end
to end for its contract, benches and reports."""

from __future__ import annotations

import json
import os

import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.rl import ENCODER_MODULES, Q_WEIGHTS
from postraining.latent_jepa.runs import Run
from postraining.tests.test_latent_jepa_text import SMALL, fake_corpus

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RL runs on CUDA")
ENCODER = ("embed.", "encoder.", "encoder_proj.")


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """A briefly pretrained parent on a mod-3 corpus: it emits parsable
    one-digit answers out of three, so RL groups can mix
    rewards and the score estimator has a nonzero gradient to apply (a
    random parent's answers never parse: all-zero rewards, no update)."""
    from postraining.latent_jepa.pretrain import main

    # 16 validation rows: the fixed panel packs each of the 40 dev episodes at most once.
    root = tmp_path_factory.mktemp("data")
    flags = {"vocab": V.VOCAB, "pad_id": V.PAD, **{k: v for k, v in SMALL.items() if k not in ("vocab", "pad_id")},
             "span_weight": 0.5, "max_len": 64}
    deterministic, workspace = torch.are_deterministic_algorithms_enabled(), os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        main(["--run-dir", str(root / "pre"), "--arm", "latent", "--data", "text",
              "--corpus-dir", str(fake_corpus(root / "c", modulus=3)), "--dm-fraction", "0.8", "--optimizer", "adamw",
              "--lr", "3e-3", "--steps", "400", "--warmup", "50", "--batch", "64", "--log-every", "100",
              "--val-every", "400", "--val-rows", "16", "--bench-every", "400", "--readout-hidden", "64",
              *(arg for k, v in flags.items() for arg in ("--" + k.replace("_", "-"), str(v)))])
    finally:  # pretraining's deterministic mode is process-global
        torch.use_deterministic_algorithms(deterministic)
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    path = root / "pre" / "final.pt"
    return path, torch.load(path, map_location="cpu", weights_only=False)["model"]


def rl(parent_path, run_dir, *flags, iters=4, slots=2):
    """A small run that names what the test varies: no group trained, the
    group baseline and AdamW alone unless ``flags`` (parsed last) say
    otherwise, where the default recipe would train both groups against the
    q critic under NorMuon (``test_default_recipe_runs_end_to_end``)."""
    from postraining.latent_jepa.rl import main

    main(["--run-dir", str(run_dir), "--pretrain", str(parent_path), "--arm", "latent", "--estimator", "score",
          "--initial-std", "0.1", "--think-slots", str(slots), "--iters", str(iters), "--prompts", "4", "--group", "4",
          "--plan-size", str(4 * iters), "--bench-every", "2", "--bench-samples", "4", "--outcome-per-module", "2",
          "--rollout-sample-every", "2", "--cull-drop", "1.0", "--no-train-encoder", "--no-train-decoder",
          "--baseline", "group", "--optimizer", "adamw", *flags])


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("flags", [("--train-encoder", "--reward", "exact"), ("--train-encoder",), ("--train-decoder",),
                                   ("--train-encoder", "--train-decoder")])
def test_main_trains_exactly_the_named_groups(parent, tmp_path, flags):
    path, initial = parent
    rl(path, tmp_path / "run", *flags, slots=0)
    final = torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    # --reward marginal is the latent score estimator's default.
    encoder, decoder, marginal = "--train-encoder" in flags, "--train-decoder" in flags, "exact" not in flags
    assert contract["trained"] == {"encoder": ["embed", "encoder", "encoder_proj"] if encoder else [],
                                   "decoder": decoder}
    moved = {name for name, value in final["model"].items() if not torch.equal(value, initial[name].cpu())}
    assert {name.split(".")[0] for name in moved} == (
        {"predictor_in", "predictor", "mu_proj"} | ({"embed", "encoder", "encoder_proj"} if encoder else set()))
    assert "prototypes" not in moved and not any(name.startswith("span_") for name in moved)
    # BatchNorm keeps its pretrained running statistics (the actor runs in eval mode).
    assert not any(name.endswith(("running_mean", "running_var")) for name in moved)
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    if encoder:
        # Under argmax decoding unmixed groups have zero group advantage, so
        # the encoder stays at the parent exactly until the first pool with
        # mixed rewards, and has moved from then on (displacement is
        # cumulative). Under --reward marginal the reward is E[R | z], which
        # is never exactly constant within a group: it moves from the first pool.
        mixed = [marginal or r["reward/mixed_group_fraction"] > 0 for r in train]
        assert any(mixed)
        first = mixed.index(True)
        assert all(r["update/encoder_displacement"] == 0 for r in train[:first])
        assert all(r["update/encoder_displacement"] > 0 for r in train[first:])
        assert any(r["grad/encoder"] > 0 for r in train)
    if decoder:
        # The exact gradient of E[R | z] reaches the prototypes from the first pool on.
        assert all(r["update/decoder_displacement"] > 0 and r["grad/decoder"] > 0 for r in train)
        assert not torch.equal(final["decoder"]["prototypes"], initial["prototypes"].cpu())
        assert all("kl/post_update_decoder_pre_step" in r for r in train)
    else:
        assert final["decoder"] is None
    if marginal:
        assert contract["decoder_policy"]["training_reward"] == "E[R | z]"
        for r in train:
            assert 0 < r["reward/expected_exact_accuracy"] < 1 and 0 <= r["reward/sampled_draw_accuracy"] <= 1
            # The pool tags are the argmax projection's, as the argmax runs' are.
            assert 0 <= r["reward/exact_accuracy"] == r["reward/mean"] <= 1
        # The parent answers mod 3 (its argmax decodes score), so E[R | z] is far from zero.
        assert sum(r["reward/expected_exact_accuracy"] for r in train) / len(train) > 0.05
    else:
        assert contract["decoder_policy"] == {"schema": "argmax"}
    bench = [r for r in rows(tmp_path / "run") if r["kind"] == "bench"]
    assert [r["step"] for r in bench] == [0, 2, 4, 4]  # dev at 0, 2, 4; sealed at 4
    assert (tmp_path / "run" / "bench_answers.html").exists() and (tmp_path / "run" / "rollout_samples.html").exists()


@pytest.mark.parametrize("flags", [("--train-encoder",), ("--train-decoder", "--reward", "marginal")])
def test_thinking_run_end_to_end(parent, tmp_path, flags):
    path, _ = parent
    rl(path, tmp_path / "run", *flags)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert contract["think"] == {"slots": 2}
    group = "encoder" if "--train-encoder" in flags else "decoder"
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    assert len(train) == 4 and all(f"update/{group}_displacement" in r for r in train)
    assert [r["step"] for r in rows(tmp_path / "run") if r["kind"] == "bench"] == [0, 2, 4, 4]
    assert (tmp_path / "run" / "bench_answers.html").exists() and (tmp_path / "run" / "rollout_samples.html").exists()
    final = torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)
    assert (final["decoder"] is None) == (group == "encoder")


def test_default_recipe_runs_end_to_end(parent, tmp_path):
    """The default recipe (MLQ 15412's) with only the run's scale and
    schedule named: one pass over the plan with a partial last batch, both
    groups trained on E[R | z], MaxRL against the own-backbone q critic,
    NorMuon with its momentum warmup and every thinking slot."""
    from postraining.latent_jepa.policy import BACKBONE_Q_SCHEMA
    from postraining.latent_jepa.rl import DEFAULT_RECIPE, main

    path, _ = parent

    main(["--run-dir", str(tmp_path / "run"), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
          "--prompts", "4", "--group", "4", "--plan-size", "14", "--bench-every", "2", "--bench-samples", "4",
          "--outcome-per-module", "2", "--rollout-sample-every", "2", "--cull-drop", "1.0"])
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert contract["rl"]["iters"] == 4 and contract["prompt_plan"]["counts"]["selected_subset"] == 14
    rl = contract["rl"]
    for key in ("objective", "baseline", "surrogate", "kl_control", "actor_lr", "optimizer", "matrix_lr"):
        assert rl[key] == DEFAULT_RECIPE[key], key
    assert contract["think"] == {"slots": DEFAULT_RECIPE["think_slots"]}
    assert contract["trained"] == {"encoder": ["embed", "encoder", "encoder_proj"], "decoder": True}
    assert contract["decoder_policy"]["training_reward"] == "E[R | z]"
    assert contract["value"]["schema"] == BACKBONE_Q_SCHEMA and contract["value"]["head_lr"] == DEFAULT_RECIPE[
        "value_lr"] and contract["value"]["weight_decay"] == DEFAULT_RECIPE["weight_decay"]
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    assert [r["perf/pool_prompts"] for r in train] == [4, 4, 4, 2]
    assert [r["perf/pool_trajectories"] for r in train] == [16, 16, 16, 8]
    assert train[0]["optim/matrix_momentum"] == DEFAULT_RECIPE["matrix_momentum_start"]
    assert all(r["update/encoder_displacement"] > 0 and r["update/decoder_displacement"] > 0 for r in train)


def test_plateau_stops_a_run_without_an_improving_bench(parent, tmp_path):
    path, _ = parent
    rl(path, tmp_path / "run", "--train-encoder", "--plateau-delta", "1.0", "--plateau-window", "2")
    out = rows(tmp_path / "run")
    (cull,) = [r for r in out if r["kind"] == "cull"]
    assert cull["step"] == 2 and cull["guard/plateau_best_iter"] == 0
    assert max(r["step"] for r in out if r["kind"] == "train") == 2
    assert [r["step"] for r in out if r["kind"] == "bench"] == [0, 2, 2]  # dev at 0 and 2; sealed at the stop
    final = torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)
    assert final["culled"] == 2


@pytest.mark.parametrize("flags", [(), ("--train-encoder",)])
def test_clipped_run_without_kl_control_keeps_its_learning_rate(parent, tmp_path, flags):
    """The defaults (--surrogate clipped, no --kl-control): one step per pool
    at the fixed --actor-lr (no adaptation, retries or rollback), the
    analytic KL, its per-action spread and the ratios logged as diagnostics,
    and exactly the named groups trained."""
    path, initial = parent
    rl(path, tmp_path / "run", "--actor-lr", "3e-3", *flags, slots=0)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]["rl"]
    assert (contract["surrogate"], contract["kl_control"], contract["clip_low"], contract["clip_high"]) == (
        "clipped", False, 0.20, 0.28)
    assert contract["target_kl"] is None and contract["kl_stop"] is None and contract["retries"] is None
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    assert all(r["optim/lr"] == 3e-3 and r["trust/epochs"] == 1 and r["trust/retries"] == 0
               and r["trust/undone"] == 0 for r in train)
    # A fresh batch: every first-epoch ratio is exactly 1, so the clip cannot bind the step.
    assert all(abs(r["ratio/pre_update_max"] - 1) < 1e-4 and abs(r["ratio/pre_update_min"] - 1) < 1e-4
               and r["clip/pre_update_fraction"] == 0 for r in train)
    assert all(r["kl/post_update_action_p50"] <= r["kl/post_update_action_p99"] <= r["kl/post_update_action_max"]
               and r["kl/post_update_action_max"] >= r["kl/post_update_thought_pre_step"] for r in train)
    mixed = [r for r in train if r["reward/mixed_group_fraction"] > 0]
    assert mixed and all(r["kl/post_update_thought_pre_step"] > 0 and r["kl/post_update_k3"] > 0 for r in mixed)
    final = torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)
    moved = {name.split(".")[0] for name, value in final["model"].items() if not torch.equal(value, initial[name].cpu())}
    assert moved == {"predictor_in", "predictor", "mu_proj"} | (set(ENCODER_MODULES) if flags else set())


def test_kl_controlled_run_keeps_the_historical_trust_region(parent, tmp_path):
    """--kl-control --surrogate unclipped, the historical runs' contract (at
    their 1e-4): each pool's learning rate is the last one's times
    clamp(sqrt(target / KL), 1/2, 2), after any retries."""
    from postraining.latent_jepa.rl import lr_factor

    path, _ = parent
    rl(path, tmp_path / "run", "--kl-control", "--surrogate", "unclipped", slots=0)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]["rl"]
    assert (contract["kl_control"], contract["target_kl"], contract["kl_stop"], contract["retries"],
            contract["actor_lr"]) == (True, 0.02, 2.0, 8, 1e-4)
    assert "clip_low" not in contract
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    assert "clip/post_update_fraction" not in train[0]
    for a, b in zip(train, train[1:]):
        if b["trust/retries"] == 0:
            assert b["optim/lr"] == pytest.approx(
                a["optim/lr"] * lr_factor(a["kl/post_update_thought_pre_step"], 0.02, 0.5, 2.0), rel=1e-6)


def step_kls(parent_path, tf32, steps):
    """The trust region's KL after actor += h * d, for each h in ``steps``:
    the parent with its encoder trained (the forced latents recomputed),
    two thinking slots, along a fixed direction d of relative size 1 on
    every trained parameter."""
    from postraining.latent_jepa import policy as P
    from postraining.latent_jepa.env import TextEnv, load_pretrained
    from postraining.latent_jepa.gate import load_grader
    from postraining.latent_jepa.rl import latent_policy, latent_terms, policy_parameters

    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        device = torch.device("cuda")
        pre = load_pretrained(parent_path, device, arm="latent", verify_corpus=False)
        model = pre.model.eval()
        decoder, _ = load_grader(None, model, device)
        env = TextEnv(pre.env.corpus, pre.env.max_answer, think=2)
        std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.1).to(device)
        g = torch.Generator(device=device).manual_seed(3)
        with torch.no_grad():
            ro = env.rollout(model, decoder, env.train.select(list(range(16))), std=std, generator=g,
                             group=4)
        params, _ = policy_parameters("latent", model, None, train_encoder=True)
        directions = [torch.randn(p.shape, generator=g, device=device) * p.detach().abs() for p in params]
        start = [p.detach().clone() for p in params]
        out = []
        with torch.no_grad():
            old = latent_policy(model, std, ro)
            region = torch.ones_like(ro.actions()[3])
            for h in steps:
                for p, d in zip(params, directions):
                    p.add_(h * d)
                out.append(float(latent_terms(model, std, None, decoder, ro, old, None, "score", region,
                                              advantage=torch.zeros(region.shape, device=device))["kl"]))
                for p, p0 in zip(params, start):
                    p.copy_(p0)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def test_main_runs_the_actor_in_ieee_fp32(parent, tmp_path, monkeypatch):
    from postraining.latent_jepa.rl import ACTOR_PRECISION

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)  # main must turn it off
    rl(parent[0], tmp_path / "run", "--train-encoder", iters=1)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert contract["precision"] == ACTOR_PRECISION == {"actor_matmul": "ieee_fp32", "critic": "bf16_autocast"}
    assert not torch.backends.cuda.matmul.allow_tf32


def test_the_trust_regions_kl_is_quadratic_in_the_step_in_ieee_fp32(parent):
    """The KL the controller holds at its target is the update's: in IEEE
    fp32 it scales as h^2 down to steps far below any real one. Under TF32
    it does not (MLQ 15375: a floor near the target that any step reaches),
    which this test also measures, so it is shown to tell the two apart."""
    steps = (1e-5, 2e-5, 4e-5)
    kl = step_kls(parent[0], False, steps)
    assert kl[0] > 0
    for a, b in zip(kl, kl[1:]):
        assert b / a == pytest.approx(4, rel=0.2), kl
    if torch.cuda.get_device_capability() >= (8, 0):  # TF32 exists from Ampere on
        rounded = step_kls(parent[0], True, steps)
        # Far from quadratic (4) and far above the IEEE KL.
        assert rounded[1] / rounded[0] < 3 and rounded[0] > 10 * kl[0], (rounded, kl)


class Interrupted(Exception):
    pass


def test_interrupted_decoder_run_resumes_to_the_same_final_state(parent, tmp_path, monkeypatch):
    path, initial = parent
    rl(path, tmp_path / "whole", "--train-decoder", "--reward", "marginal", slots=0)
    save = Run.save

    def save_then_stop(self, payload, name):
        out = save(self, payload, name)
        if name == "latest.pt" and payload["iter"] == 2:
            raise Interrupted
        return out

    monkeypatch.setattr(Run, "save", save_then_stop)
    with pytest.raises(Interrupted):
        rl(path, tmp_path / "split", "--train-decoder", "--reward", "marginal", slots=0)
    monkeypatch.setattr(Run, "save", save)
    rl(path, tmp_path / "split", "--train-decoder", "--reward", "marginal", slots=0)
    whole, split = (torch.load(tmp_path / d / "final.pt", map_location="cpu", weights_only=False)
                    for d in ("whole", "split"))
    # A resume of a run that moved: the comparison below is not of two parents.
    assert not torch.equal(whole["model"]["mu_proj.out.weight"], initial["mu_proj.out.weight"].cpu())
    for key in ("model", "thought_std", "decoder"):
        for name, value in whole[key].items():
            torch.testing.assert_close(split[key][name], value, rtol=0, atol=1e-6, msg=f"{key}.{name}")


@pytest.mark.parametrize("optimizer", [(), ("--optimizer", "normuon", "--no-kl-control", "--actor-lr", "1e-5",
                                       "--matrix-lr", "1e-4")])
def test_q_baseline_run_fits_its_critic_and_resumes_exactly(parent, tmp_path, monkeypatch, optimizer):
    """``--baseline q`` on the next run's flags (MaxRL by default): the
    critic is its own copy of the parent's backbone (equal at the start,
    trained apart from the actor), starts at zero (no change along the row,
    so alpha = 0), fits on every pool, logs its weights and held-out fit,
    and an interrupted run resumes to the same actor, std head and critic,
    optimizer states included."""
    from postraining.latent_jepa.policy import BACKBONE_MODULES, BACKBONE_Q_SCHEMA

    path, initial = parent
    flags = ("--train-encoder", "--reward", "marginal", "--baseline", "q", *optimizer)
    rl(path, tmp_path / "whole", *flags, slots=2)
    contract = json.loads((tmp_path / "whole" / "manifest.json").read_text())["contract"]
    assert contract["value"]["schema"] == BACKBONE_Q_SCHEMA and contract["rl"]["baseline"] == "q"
    assert contract["rl"]["objective"] == "maxrl"
    # The parent's state dict also holds the encoder projector's BatchNorm buffers, which the count excludes.
    n_backbone = sum(1 for name in initial if name.split(".")[0] in BACKBONE_MODULES and ".running_" not in name)
    assert contract["value"]["init"]["parameters_checked_equal"] == n_backbone > 0
    assert contract["value"]["weight_decay"] == 0.0 and contract["value"]["optimizer"] == (
        "normuon" if optimizer else "adamw")
    train = [r for r in rows(tmp_path / "whole") if r["kind"] == "train"]
    # The zero-init head's c_t - c_0 is identically zero, so alpha is; and its backbone gets no gradient yet.
    assert train[0]["q/alpha"] == train[0]["q/alpha_std"] == 0.0 and train[0]["q/prompt_mean"] == 0.0
    assert train[0]["grad/q_backbone"] == 0.0 and train[-1]["grad/q_backbone"] > 0
    assert train[-1]["q/backbone_displacement"] > 0
    assert contract["value"]["weights"] == Q_WEIGHTS and "ema" not in contract["value"]
    keys = ("q/mse_heldout", "q/action_r2_heldout", "q/adam_snr_head", "q/adam_snr_backbone", "q/level_prompt_sq_err",
            "q/loss", "grad/q_head", "maxrl/level_mean", "maxrl/decoder_coef_mean")
    for r in train:
        assert all(k in r for k in keys)
    if optimizer:
        # Pretraining's momentum warmup, one update per iteration.
        assert [r["optim/matrix_momentum"] for r in train[:2]] == pytest.approx([0.85, 0.85 + 0.1 / 300])
    whole = torch.load(tmp_path / "whole" / "final.pt", map_location="cpu", weights_only=False)
    assert whole["value"]["head.weight"].abs().sum() > 0
    # The critic's backbone moved from the parent, and apart from the actor's.
    moved = [n for n, v in whole["value"].items() if n.startswith("backbone.")
             and not torch.equal(v, initial[n.removeprefix("backbone.")].cpu())]
    assert moved and any(not torch.equal(whole["value"][n], whole["model"][n.removeprefix("backbone.")])
                         for n in moved)
    save = Run.save

    def save_then_stop(self, payload, name):
        out = save(self, payload, name)
        if name == "latest.pt" and payload["iter"] == 2:
            raise Interrupted
        return out

    monkeypatch.setattr(Run, "save", save_then_stop)
    with pytest.raises(Interrupted):
        rl(path, tmp_path / "split", *flags, slots=2)
    monkeypatch.setattr(Run, "save", save)
    rl(path, tmp_path / "split", *flags, slots=2)
    split = torch.load(tmp_path / "split" / "final.pt", map_location="cpu", weights_only=False)
    for key in ("model", "thought_std", "value"):
        for name, value in whole[key].items():
            torch.testing.assert_close(split[key][name], value, rtol=0, atol=1e-6, msg=f"{key}.{name}")
    after = [r for r in rows(tmp_path / "split") if r["kind"] == "train"]
    assert [r["q/alpha"] for r in after[-2:]] == pytest.approx([r["q/alpha"] for r in train[-2:]], abs=1e-6)


def test_maxrl_run_trains_both_groups(parent, tmp_path):
    """``--objective maxrl`` on the next run's flags end to end: both groups
    move, the contract records the objective, and the coefficient telemetry
    lies in Algorithm 1's range (the coefficients themselves and the
    gradients are tested exactly on the CPU)."""
    path, initial = parent
    rl(path, tmp_path / "run", "--objective", "maxrl", "--train-encoder", "--train-decoder", slots=0)
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert contract["rl"]["objective"] == "maxrl" and contract["decoder_policy"]["training_reward"] == "E[R | z]"
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    for r in train:
        assert 0 <= r["maxrl/any_success_mean"] <= 1 and 0 <= r["maxrl/zero_actor_group_fraction"] <= 1
        # N c_i lies in [1, N - 1] and N a_i in [-1, N - 1] (N = 4).
        assert 1 <= r["maxrl/decoder_coef_mean"] <= 3 and r["maxrl/actor_coef_rms"] <= 3
        assert r["grad/decoder"] > 0 and r["update/decoder_displacement"] > 0 and r["update/encoder_displacement"] > 0
    final = torch.load(tmp_path / "run" / "final.pt", map_location="cpu", weights_only=False)
    assert not torch.equal(final["decoder"]["prototypes"], initial["prototypes"].cpu())


def test_action_value_credit_runs_on_the_default_recipe(parent, tmp_path):
    """``--q-credit action_value`` on the default recipe: the contract
    names the credit; the fresh critic's action term is exactly zero at the
    first pool (zero head), so its coefficient is -w m there; the credit's
    telemetry and its agreement with plain MaxRL's gradient are logged."""
    from postraining.latent_jepa.rl import Q_CREDIT, main

    path, _ = parent
    main(["--run-dir", str(tmp_path / "run"), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
          "--q-credit", "action_value", "--think-slots", "2", "--iters", "4", "--prompts", "4", "--group", "4",
          "--plan-size", "16", "--bench-every", "2", "--bench-samples", "4", "--outcome-per-module", "2",
          "--rollout-sample-every", "2", "--cull-drop", "1.0", "--diagnostic-every", "1"])
    contract = json.loads((tmp_path / "run" / "manifest.json").read_text())["contract"]
    assert contract["value"]["credit"] == Q_CREDIT["action_value"] and "weights" not in contract["value"]
    assert contract["rl"]["q_credit"] == "action_value" and contract["rl"]["objective"] == "maxrl"
    train = [r for r in rows(tmp_path / "run") if r["kind"] == "train"]
    assert train[0]["q/action_term_rms"] == 0.0 and train[-1]["q/action_term_rms"] > 0
    assert all(r["q/level_term_rms"] > 0 and "q/variance_reduction" not in r for r in train)
    assert all(-1 <= r["q/credit_return_corr"] <= 1 and -1 <= r["debug/cos_score_group"] <= 1 for r in train)
    assert all(r["update/encoder_displacement"] > 0 for r in train)
