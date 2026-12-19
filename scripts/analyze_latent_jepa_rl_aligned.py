"""Endpoints of the main-aligned latent RL runs
(docs/latent_jepa/latent_jepa_rl_main_aligned_protocol_20261027.md): each arm's paired
change from its own iteration 0.

Reads each run's ``outcomes_dev_iter{N}.jsonl`` (the 4,608-prompt dev panel,
decided deterministically and by policy samples) and main-tagged
``metrics.jsonl``. Fails unless each run is the protocol's (score estimator,
16 attempts, 8 bench samples), finished or stopped by a rule, and valid:
- each arm's iteration-0 deterministic outcomes equal, row for row, those of
  the earlier fork run on the same parent (``--*-reference``);
- the two arms' prompt plans are identical;
- every bench uses the same panel.

Reports, per arm and dev bench, the paired change in deterministic accuracy
with a module-stratified prompt-bootstrap CI95, fixed and broken prompts, the
paired changes in sampled avg@k and maj@k (main's tie-break, in expectation)
and pass@k, the exposure and wall time, the stop reason, and the run's
telemetry. A required tag missing from a run fails the analysis. Analysis
only: no model runs. ``--out`` belongs under ``postraining/runs/``; its
``tensorboard/<arm>/`` directories carry identical tags, so the dashboard
overlays the arms as it does main's runs.

    python scripts/analyze_latent_jepa_rl_aligned.py --latent RUN --latent-reference OLD \\
        --token RUN --token-reference OLD --out postraining/runs/NAME
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postraining.latent_jepa.policy import POLICY_SCHEMA  # noqa: E402
from postraining.latent_jepa.rl import ROLLOUT_SCHEMA, majority_correct  # noqa: E402
from scripts.analyze_latent_jepa_rl_onepass import contrast, load_outcomes, metrics, rewards, same_panel  # noqa: E402

POLICY_SCHEMAS = {"latent": POLICY_SCHEMA, "token": "categorical_temperature/v1"}
# The protocol's runs; anything else is not this comparison.
PROTOCOL = {"estimator": "score", "group": 16, "samples": 8}
# Every train row carries these (rl.py); a missing one is a broken run or a stale script.
TELEMETRY = {
    "both": ("reward/mean", "reward/exact_accuracy", "reward/mixed_group_fraction", "reward/ended_fraction",
             "behavior/actions_per_trajectory", "behavior/decoded_flip_fraction", "loss/policy", "optim/lr",
             "optim/adam_snr", "trust/retries", "trust/undone", "advantage/std", "perf/collect_seconds",
             "perf/update_seconds"),
    "latent": ("kl/post_update_thought_pre_step", "kl/post_update_thought_scale_pre_step", "trust/scale_kl_share",
               "behavior/thought_component_std", "behavior/thought_log_std_state_spread",
               "behavior/sampled_noise_norm", "debug/rollout_replay_mean_gap", "optim/std_adam_snr"),
    "token": ("kl/post_update_token_pre_step", "entropy/policy_mean"),
}


def sampled(rows: list[dict]) -> dict[str, np.ndarray]:
    """Per prompt: avg@k, maj@k (expected tie-break) and pass@k of the policy samples."""
    draws = np.array([r["sampled_rewards"] for r in rows], dtype=np.float64)
    return {"avg": draws.mean(1), "pass": (draws.max(1) > 0).astype(np.float64),
            "maj": np.array([majority_correct(r["sampled_answers"], r["target"]) for r in rows])}


def telemetry(rows: list[dict], arm: str) -> dict:
    train = [r for r in rows if r["kind"] == "train"]
    out = {}
    for key in TELEMETRY["both"] + TELEMETRY[arm]:
        missing = sum(key not in r for r in train)
        if missing:
            raise SystemExit(f"{arm}: {key} missing from {missing} of {len(train)} train rows")
        values = np.array([r[key] for r in train])
        tenth = max(1, len(values) // 10)
        out[key] = {"mean": float(values.mean()), "first_tenth": float(values[:tenth].mean()),
                    "last_tenth": float(values[-tenth:].mean()), "min": float(values.min()),
                    "max": float(values.max()), "n": len(values)}
    return out


def stop(rows: list[dict]) -> dict | None:
    cull = next((r for r in rows if r["kind"] == "cull"), None)
    if cull is None:
        return None
    reason = ("std_band" if "guard/std_ratio" in cull else "scale_kl" if "guard/scale_kl" in cull
              else "plateau" if "guard/plateau_best_iter" in cull else "dev_accuracy")
    return {"step": cull["step"], "reason": reason, **{k: v for k, v in cull.items() if k.startswith("guard/")}}


def arm_report(run: Path, reference: Path, arm: str, reps: int) -> tuple[dict, dict]:
    contract = json.loads((run / "manifest.json").read_text())["contract"]
    if contract["arm"] != arm or contract["policy"]["schema"] != POLICY_SCHEMAS[arm] \
            or contract["rollout"]["schema"] != ROLLOUT_SCHEMA:
        raise SystemExit(f"{run}: not an aligned {arm} run")
    got = {"estimator": contract["rl"]["estimator"], "group": contract["rollout"]["group"],
           "samples": contract["bench"]["samples"]}
    if got != PROTOCOL:
        raise SystemExit(f"{run}: {got} is not the protocol's {PROTOCOL}")
    outcomes = load_outcomes(run)
    if 0 not in outcomes:
        raise SystemExit(f"{run}: no iteration-0 bench")
    base = outcomes[0]
    old = load_outcomes(reference)[0]
    modules = np.array([r["module"] for r in base])
    initial, initial_sampled = rewards(base), sampled(base)
    rows = metrics(run)
    train = [r for r in rows if r["kind"] == "train"]
    benches = {}
    for it, bench in outcomes.items():
        if not same_panel(base, bench):
            raise SystemExit(f"{run}: the iteration-{it} panel differs from iteration 0's")
        now = sampled(bench)
        entry = {"deterministic_accuracy_pct": 100 * float(rewards(bench).mean()),
                 **{f"sampled_{k}_pct": 100 * float(v.mean()) for k, v in now.items()}}
        if it:
            entry["deterministic_change"] = contrast(rewards(bench) - initial, modules, reps, it)
            for k in now:
                entry[f"sampled_{k}_change"] = contrast(now[k] - initial_sampled[k], modules, reps, it + 1)
        benches[it] = entry
    last = max(outcomes)
    upto = [r for r in train if r["step"] <= last]
    if not (same_panel(base, old) and [r["answer"] for r in base] == [r["answer"] for r in old]
            and bool((initial == rewards(old)).all())):
        raise SystemExit(f"{run}: iteration-0 outcomes differ from the reference {reference}")
    finished = stop(rows) is not None or last == contract["rl"]["iters"]
    if not finished:
        raise SystemExit(f"{run}: neither finished nor stopped (last bench {last})")
    validity = {"iteration0_equals_reference": True, "reference": str(reference)}
    report = {"run": str(run), "manifest_sha256": hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest(),
              "policy": contract["policy"], "validity": validity, "stop": stop(rows), "last_bench": last,
              "exposure": {"iterations": len(upto), "trajectories": int(sum(r["perf/pool_trajectories"] for r in upto)),
                           "train_seconds": upto[-1]["perf/train_seconds"] if upto else 0.0},
              "benches": benches, "telemetry": telemetry(rows, arm)}
    return report, contract


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ("latent", "token"):
        ap.add_argument(f"--{arm}", type=Path, required=True)
        ap.add_argument(f"--{arm}-reference", type=Path, required=True,
                        help="the earlier fork run on the same parent, for the iteration-0 check")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=10000)
    args = ap.parse_args(argv)
    arms, contracts = {}, {}
    for arm in ("latent", "token"):
        arms[arm], contracts[arm] = arm_report(getattr(args, arm), getattr(args, f"{arm}_reference"), arm, args.reps)
    if contracts["latent"]["prompt_plan"] != contracts["token"]["prompt_plan"]:
        raise SystemExit("the arms' prompt plans differ")
    report = {"plans_identical": True, "arms": arms}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(report, indent=2))
    from torch.utils.tensorboard import SummaryWriter

    for arm, r in arms.items():
        with SummaryWriter(str(args.out / "tensorboard" / arm)) as writer:
            for it, b in r["benches"].items():
                writer.add_scalar("paired/deterministic_accuracy_pct", b["deterministic_accuracy_pct"], it)
                for k in ("avg", "maj", "pass"):
                    writer.add_scalar(f"paired/sampled_{k}_pct", b[f"sampled_{k}_pct"], it)
                if "deterministic_change" in b:
                    c = b["deterministic_change"]
                    writer.add_scalar("paired/deterministic_change_pp", c["mean_pp"], it)
                    writer.add_scalar("paired/deterministic_change_ci95_low_pp", c["ci95_pp"][0], it)
                    writer.add_scalar("paired/deterministic_change_ci95_high_pp", c["ci95_pp"][1], it)
                    writer.add_scalar("paired/sampled_avg_change_pp", b["sampled_avg_change"]["mean_pp"], it)
    lines = ["# Main-aligned latent RL: endpoints", "",
             f"Plans identical: {report['plans_identical']}.", ""]
    for arm, r in arms.items():
        lines += [f"## {arm}", "", f"Policy: `{json.dumps(r['policy'])}`. Validity: `{json.dumps(r['validity'])}`. "
                  f"Stop: `{json.dumps(r['stop'])}`. Exposure: `{json.dumps(r['exposure'])}`.", "",
                  "| iteration | deterministic % | change pp [CI95] | fixed / broken | avg@k change pp | "
                  "maj@k change pp | pass@k change pp |", "|---:|---:|---|---|---:|---:|---:|"]
        for it, b in r["benches"].items():
            c = b.get("deterministic_change")
            cells = [f"{c['mean_pp']:+.2f} [{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}]",
                     f"{c['improved']} / {c['worsened']}"] + [f"{b[f'sampled_{k}_change']['mean_pp']:+.2f}"
                                                               for k in ("avg", "maj", "pass")] if c else ["—"] * 5
            lines.append(f"| {it} | {b['deterministic_accuracy_pct']:.2f} | " + " | ".join(cells) + " |")
        lines.append("")
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
