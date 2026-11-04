"""Pre-registered matched-step comparison of a latent-JEPA training arm against 15438.

NOTES.md 2026-10-29 (two-arm pre-registration and its amendment) fixes the rule:
the dev deterministic-accuracy difference must be >= 2 pp averaged over benches
3000-6000, have the same sign at every one of those benches, and come with no
pass@8 loss whose paired per-prompt CI excludes zero; anything else is
"unresolved". The attribution table stratifies dev prompts by 15438's iteration-0
outcomes (the parent policy): hard (det wrong, 0/8 sampled right), reachable
(det wrong, >=1/8), solved (det right).

Usage: python docs/local/ljepa_arm_compare.py ARM_RUN_DIR [--control RUN_DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "postraining/runs/ljepa_rl_think8_latent_clip_nokl_lr1e-5_std0.10_enc_dec_marginal_maxrl_group_nocritic_normuon_mwarm_v1_20261029"
BENCHES = (3000, 3500, 4000, 4500, 5000, 5500, 6000)
BAR = 0.02
BOOT = 10000


def plan_hashes(run):
    plan = json.loads((run / "manifest.json").read_text())["contract"]["prompt_plan"]
    return plan["order_sha256"], plan["prefix"]["order_sha256"]


def outcomes(run, step):
    """Per-prompt (det correct, any of 8 sampled correct), keyed by (module, question)."""
    out = {}
    for line in (run / f"outcomes_dev_iter{step}.jsonl").open():
        r = json.loads(line)
        key = (r["module"], r["question"])
        if key in out:
            raise SystemExit(f"{run.name}: duplicate dev prompt {key} at {step}")
        out[key] = (r["reward"] > 0.5, any(x > 0.5 for x in r["sampled_rewards"]))
    return out


def ci(diff, rng):
    """Mean and 95% paired-bootstrap CI of a per-prompt difference vector."""
    idx = rng.integers(0, len(diff), (BOOT, len(diff)))
    means = diff[idx].mean(1)
    return diff.mean(), *np.quantile(means, (0.025, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", type=Path)
    ap.add_argument("--control", type=Path, default=CONTROL)
    args = ap.parse_args()
    arm, control = args.arm.resolve(), args.control.resolve()

    if plan_hashes(arm) != plan_hashes(control):
        raise SystemExit(f"prompt plan differs: {plan_hashes(arm)} vs {plan_hashes(control)}")

    base = outcomes(control, 0)
    keys = sorted(base)
    stratum = np.array(["solved" if base[k][0] else "reachable" if base[k][1] else "hard" for k in keys])

    det = {}
    pass8 = {}
    for step in BENCHES:
        a, c = outcomes(arm, step), outcomes(control, step)
        if set(a) != set(keys) or set(c) != set(keys):
            raise SystemExit(f"dev panel differs at {step}")
        det[step] = np.array([a[k][0] for k in keys], float) - np.array([c[k][0] for k in keys], float)
        pass8[step] = np.array([a[k][1] for k in keys], float) - np.array([c[k][1] for k in keys], float)

    rng = np.random.default_rng(0)
    print(f"arm      {arm.name}\ncontrol  {control.name}\nprompts  {len(keys)}")
    print("\nstep   det diff [95% CI]              pass@8 diff [95% CI]")
    pass8_loss = False
    for step in BENCHES:
        d, p = ci(det[step], rng), ci(pass8[step], rng)
        pass8_loss |= p[2] < 0
        print(f"{step:5d}  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]   {p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}]")

    mean_det = np.mean([det[s] for s in BENCHES], 0)
    avg = ci(mean_det, rng)
    signs = {np.sign(det[s].mean()) for s in BENCHES}
    print(f"\naverage over {BENCHES[0]}-{BENCHES[-1]}: det {avg[0]:+.4f} [{avg[1]:+.4f}, {avg[2]:+.4f}]")

    print("\nstratum    n     det diff averaged over benches [95% CI]")
    for name in ("hard", "reachable", "solved"):
        sel = stratum == name
        s = ci(mean_det[sel], rng)
        print(f"{name:9s} {sel.sum():5d}  {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}]")

    if abs(avg[0]) >= BAR and len(signs) == 1 and not pass8_loss:
        verdict = "arm_wins" if avg[0] > 0 else "arm_loses"
    else:
        verdict = "unresolved"
    print(f"\nverdict  {verdict}  (bar {BAR}, one sign: {len(signs) == 1}, pass@8 CI loss: {pass8_loss})")


if __name__ == "__main__":
    main()
