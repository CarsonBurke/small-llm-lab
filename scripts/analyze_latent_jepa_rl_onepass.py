"""Endpoints of the one-pass latent RL comparison
(docs/latent_jepa/latent_jepa_rl_onepass_protocol_20261027.md): a critic arm (pathwise
or expected) against the score control.

Reads each arm's ``outcomes_dev_iter{N}.jsonl`` (mean-latent free runs on the
fixed 256-per-module dev panel), checks the validity criteria (identical
iteration-0 outcomes and prompt plans), and reports the two co-primary paired
accuracy contrasts, C_rollouts (critic arm at --matched against score at
--score-matched, matched environment rollouts) and C_iterations (both at
--matched), with module-stratified prompt-bootstrap 95% intervals, plus
telemetry summaries. Analysis only: no model runs. ``--out`` belongs under
``postraining/runs/`` so its ``tensorboard/`` (both arms' panel curves and
changes from initial, per dev bench) reaches the post-training dashboard.

    python scripts/analyze_latent_jepa_rl_onepass.py --score RUN --critic RUN --out postraining/runs/NAME
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

KEYS = ("module", "question", "target")


def load_outcomes(run: Path) -> dict[int, list[dict]]:
    out = {}
    for path in run.glob("outcomes_dev_iter*.jsonl"):
        out[int(path.stem.removeprefix("outcomes_dev_iter"))] = [json.loads(line) for line in open(path)]
    return dict(sorted(out.items()))


def rewards(rows: list[dict]) -> np.ndarray:
    return np.array([r["reward"] for r in rows], dtype=np.float64)


def same_panel(a: list[dict], b: list[dict]) -> bool:
    return len(a) == len(b) and all(all(x[k] == y[k] for k in KEYS) for x, y in zip(a, b))


def bootstrap(diff: np.ndarray, modules: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    """Module-stratified prompt bootstrap CI95 of mean(diff)."""
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(modules == m) for m in np.unique(modules)]
    means = np.empty(reps)
    n = len(diff)
    for i in range(reps):
        means[i] = sum(diff[rng.choice(s, len(s))].sum() for s in strata) / n
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def contrast(diff: np.ndarray, modules: np.ndarray, reps: int, seed: int) -> dict:
    lo, hi = bootstrap(diff, modules, reps, seed)
    return {"mean_pp": 100 * float(diff.mean()), "ci95_pp": [100 * lo, 100 * hi],
            "improved": int((diff > 0).sum()), "worsened": int((diff < 0).sum()), "n": len(diff)}


def metrics(run: Path) -> list[dict]:
    return [json.loads(line) for line in open(run / "metrics.jsonl")]


def telemetry(rows: list[dict]) -> dict:
    train = [r for r in rows if r["kind"] == "train"]
    out = {}
    for key in ("diag/cos_pathwise_score", "diag/cos_pathwise_unmasked", "candidate_mass", "candidate_q_spread",
                "candidate_best_not_top", "argmax_outside_candidates", "branch_reward", "branch_rows",
                "branch_targeted_q", "branch_targeted_reward", "branch_targeted_bias", "branch_uniform_q",
                "branch_uniform_reward", "branch_uniform_bias", "branch_decoded_gap", "critic_rollouts",
                "adv_sq", "adv_nonzero", "adv_row_sq", "diag/cos_score_group", "diag/norm_ratio_score_group",
                "adam_snr", "support_fraction", "critic_fresh_ce",
                "critic_gap", "calib_sq_err_debiased", "exploit_rate", "reward", "mixed_groups", "kl", "flip_rate",
                "null_answer", "length", "retries", "undone"):
        values = np.array([r[key] for r in train if key in r])
        if len(values):
            half = len(values) // 2
            out[key] = {"mean": float(values.mean()), "se": float(values.std(ddof=1) / np.sqrt(len(values)))
                        if len(values) > 1 else None, "first_half": float(values[:half].mean()) if half else None,
                        "second_half": float(values[half:].mean()), "n": len(values)}
    return out


def arm_name(contract: dict) -> str:
    """The estimator, qualified for score variants by baseline, mask and scale."""
    rl = contract.get("rl", {})
    name = rl.get("estimator", "critic")
    if name != "score":
        return name
    if rl.get("baseline", "group") != "group":
        name += f"_{rl['baseline']}"
    if rl.get("mask_score"):
        name += "_mask"
    if contract.get("scale") not in (None, 0.05):
        name += f"_s{contract['scale']}"
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--critic", type=Path, required=True, help="the critic arm's run (pathwise or expected)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matched", type=int, default=8000, help="critic-arm iteration of both endpoints")
    ap.add_argument("--score-matched", type=int, default=12000, help="score iteration at matched total rollouts")
    ap.add_argument("--reps", type=int, default=10000)
    args = ap.parse_args(argv)
    manifests = {path: json.loads((path / "manifest.json").read_text())["contract"]
                 for path in (args.score, args.critic)}
    name = arm_name(manifests[args.critic])
    if name == arm_name(manifests[args.score]):
        ap.error("--critic must differ from the score control")
    runs = {"score": args.score, name: args.critic}
    manifests = {arm: manifests[path] for arm, path in runs.items()}
    outcomes = {arm: load_outcomes(path) for arm, path in runs.items()}
    base = outcomes["score"][0]
    modules = np.array([r["module"] for r in base])
    validity = {
        "iteration0_identical": same_panel(base, outcomes[name][0]) and bool(
            (rewards(base) == rewards(outcomes[name][0])).all()
            and [r["answer"] for r in base] == [r["answer"] for r in outcomes[name][0]]),
        "plans_identical": manifests["score"]["prompt_plan"] == manifests[name]["prompt_plan"],
        "panels_identical_at_every_bench": all(same_panel(base, rows) for arm in outcomes
                                               for rows in outcomes[arm].values()),
        "critic_arm": name,
        "critic_gate_pass": manifests[name]["critic_gate_pass"],
        "culled": {arm: next((r["step"] for r in metrics(path) if r["kind"] == "cull"), None)
                   for arm, path in runs.items()},
    }
    initial = rewards(base)
    curves = {arm: {it: 100 * float(rewards(rows).mean()) for it, rows in o.items()} for arm, o in outcomes.items()}
    own = {arm: {it: contrast(rewards(rows) - initial, modules, args.reps, it) for it, rows in o.items() if it}
           for arm, o in outcomes.items()}
    # A culled critic arm enters both endpoints at its last bench (a negative result, not a missing one).
    endpoints = {}
    at = min(args.matched, max(outcomes[name]))
    if at in outcomes[name]:
        own_rewards = rewards(outcomes[name][at])
        for endpoint, it in (("C_rollouts", args.score_matched), ("C_iterations", at)):
            if it in outcomes["score"]:
                endpoints[endpoint] = {"critic_iter": at, "score_iter": it,
                                       **contrast(own_rewards - rewards(outcomes["score"][it]), modules, args.reps, 7)}
    report = {"inputs": {arm: {"run": str(path), "manifest_sha256": hashlib.sha256(
        (path / "manifest.json").read_bytes()).hexdigest()} for arm, path in runs.items()},
        "panel": {"prompts": len(base), "modules": len(np.unique(modules))},
        "validity": validity, "accuracy_pp": curves, "own_change_vs_initial": own, "endpoints": endpoints,
        "telemetry": {arm: telemetry(metrics(path)) for arm, path in runs.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(report, indent=2))
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(str(args.out / "tensorboard")) as writer:
        for arm in curves:
            for it, acc in curves[arm].items():
                writer.add_scalar(f"dev_panel_accuracy_pp/{arm}", acc, it)
                if it in own[arm]:
                    c = own[arm][it]
                    writer.add_scalar(f"change_vs_initial_pp/{arm}", c["mean_pp"], it)
                    writer.add_scalar(f"change_vs_initial_ci95_low_pp/{arm}", c["ci95_pp"][0], it)
                    writer.add_scalar(f"change_vs_initial_ci95_high_pp/{arm}", c["ci95_pp"][1], it)
    lines = ["# One-pass latent RL comparison: endpoints", "",
             f"Panel: {len(base)} dev prompts, {len(np.unique(modules))} modules. Validity: "
             + json.dumps(validity), "", "| arm | iteration | accuracy % | change vs initial pp [CI95] |",
             "|---|---:|---:|---|"]
    for arm in curves:
        for it, acc in curves[arm].items():
            c = own[arm].get(it)
            lines.append(f"| {arm} | {it} | {acc:.2f} | " + (f"{c['mean_pp']:+.2f} [{c['ci95_pp'][0]:+.2f}, "
                                                              f"{c['ci95_pp'][1]:+.2f}]" if c else "—") + " |")
    lines += ["", f"| endpoint | {name} iter | score iter | {name} − score pp [CI95] | improved / worsened |",
              "|---|---:|---:|---|---|"]
    for endpoint, e in endpoints.items():
        lines.append(f"| {endpoint} | {e['critic_iter']} | {e['score_iter']} | {e['mean_pp']:+.2f} "
                     f"[{e['ci95_pp'][0]:+.2f}, {e['ci95_pp'][1]:+.2f}] | {e['improved']} / {e['worsened']} |")
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
