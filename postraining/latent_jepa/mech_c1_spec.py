"""The pre-registered causal specs, built mechanically from the probe report
and the necessity v2 outcomes (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md
§5.3a). CPU only; reads JSON, runs no model. ``--kind``:

- ``single`` (C1 job 1, ``mech_causal``): for each primary interchange
  (``PRIMARY``) on the site checkpoint, the site, rank and L2 are the probe
  report's site rule (``mech_probe_report.site``) for the variable's own probe
  target; the plausible effect is necessity v2's single-slot foreign-swap
  change rate at that site's slot.
- ``multislot`` (``mech_multislot``): each primary interchange at every slot
  where its probe decodes it (``mech_probe_report.slot_sites``); the plausible
  effect is necessity v2's all-slot foreign-swap change rate.
- ``paths`` (C3, ``mech_paths``): every primary module and path condition;
  the plausible effect is the all-slot foreign-swap change rate for the donor
  conditions and the no-think change rate for the removals (the readout
  knockout and latest-only).

A change rate is the share, among the prompts the checkpoint answers
correctly in necessity's control run, whose deterministic answer the
condition changes. It is a **lenient ceiling**, not a forecast: the foreign
donors are mostly other modules' prompts (a larger perturbation than a
within-module swap), any change counts (an exact counterfactual is a subset),
and it is a point estimate on 42-255 prompts. The jobs label a spec
underpowered, at their actual N, when even this ceiling minus the control
rate p0 is below the MDE. So "underpowered" is a firm label, and its absence
does not mean adequately powered.

The Holm family is the primary specs times both controls (random subspace,
matched magnitude; C1) or times one null (C3), times the primary checkpoints;
the MDE convention is the exact McNemar test at alpha / family (Holm's first
step), power 0.8, control rate ``P0``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from . import mech_paths as P
from .mech_causal import CONTROLS, SPEC_SCHEMA
from .mech_multislot import SPEC_SCHEMA as MULTISLOT_SCHEMA
from .mech_paths import SPEC_SCHEMA as PATHS_SCHEMA
from .runs import sha256_file

SCHEMA = SPEC_SCHEMA
P0, ALPHA, POWER = 0.02, 0.05, 0.8
PRIMARY = (
    ("numbers__place_value", "place"), ("numbers__place_value", "left_index"),
    ("numbers__place_value", "digit"), ("numbers__place_value", "length"),
    ("comparison__sort", "descending"), ("comparison__sort", "first_index"),
    ("arithmetic__div", "negative"), ("arithmetic__add_or_sub", "negative"),
    ("numbers__round_number", "round_up"), ("numbers__round_number", "exponent"),
)
SHORT = {"numbers__place_value": "pv", "comparison__sort": "sort", "arithmetic__div": "div",
         "arithmetic__add_or_sub": "addsub", "numbers__round_number": "round"}


def foreign_slot_rates(outcomes: Path) -> dict[str, dict[int, tuple[float, int]]]:
    """Per module and slot: (the foreign-slot change rate among control-correct prompts, their N)."""
    changed, n = defaultdict(lambda: defaultdict(int)), defaultdict(int)
    with open(outcomes) as fh:
        for line in fh:
            r = json.loads(line)
            if r["control"]["reward"] != 1:
                continue
            n[r["module"]] += 1
            for key, v in r.items():
                if key.startswith("foreign_slot"):
                    changed[r["module"]][int(key[len("foreign_slot"):])] += v["answer"] != r["control"]["answer"]
    return {m: {s: (c / n[m], n[m]) for s, c in sorted(changed[m].items())} for m in changed}


def condition_rates(outcomes: Path, condition: str) -> dict[str, tuple[float, int]]:
    """Per module: (the share of control-correct prompts whose deterministic
    answer ``condition`` changes, their N)."""
    changed, n = defaultdict(int), defaultdict(int)
    with open(outcomes) as fh:
        for line in fh:
            r = json.loads(line)
            if r["control"]["reward"] == 1:
                n[r["module"]] += 1
                changed[r["module"]] += r[condition]["answer"] != r["control"]["answer"]
    return {m: (changed[m] / n[m], n[m]) for m in n}


def plan_header(schema: str, checkpoint: str, primary_labels: list[str], family: int) -> dict:
    return {"schema": schema, "site_checkpoint": checkpoint, "primary_labels": primary_labels,
            "holm_family": family, "familywise_alpha": ALPHA,
            "mde": {"p0": P0, "alpha": ALPHA / family, "power": POWER}}


def build_multislot(report: dict, all_slot: dict, checkpoint: str, primary_labels: list[str]) -> dict:
    """The multi-slot interchange: each primary variable swapped at every slot
    where its probe decodes it (``mech_probe_report.slot_sites``), each slot at
    its own most selective cell; the ceiling is necessity v2's all-slot
    foreign-swap change rate."""
    specs = []
    for module, variable in PRIMARY:
        per_slot = report["slot_sites"].get(checkpoint, {}).get(module, {}).get(variable)
        sites = [{k: v for k, v in s.items() if k != "decodable"} for s in per_slot or [] if s["decodable"]]
        if not sites:
            raise SystemExit(f"{checkpoint} {module} {variable}: decodable at no slot")
        effect, n = all_slot[module]
        specs.append({"id": f"{SHORT[module]}_{variable}", "module": module, "variable": variable,
                      "target": variable, "sites": sites, "primary": True, "plausible_effect": effect,
                      "necessity_n": n})
    return {**plan_header(MULTISLOT_SCHEMA, checkpoint, primary_labels,
                          len(specs) * len(CONTROLS) * len(primary_labels)), "specs": specs}


def build_paths(foreign: dict, no_think: dict, checkpoint: str, primary_labels: list[str]) -> dict:
    """C3: every primary (module, condition) against its null; the ceiling is
    necessity v2's all-slot foreign change rate for the donor conditions and
    its no-think rate for the readout knockout and latest-only."""
    specs = []
    for module in P.PRIMARY_MODULES:
        for cond in P.PRIMARY_CONDITIONS:
            effect, n = (no_think if cond in P.REMOVAL_CONDITIONS else foreign)[module]
            specs.append({"id": f"{SHORT[module]}_{cond}", "module": module, "condition": cond, "primary": True,
                          "plausible_effect": effect, "necessity_n": n})
    return {**plan_header(PATHS_SCHEMA, checkpoint, primary_labels, len(specs) * len(primary_labels)),
            "secondary_modules": list(P.SECONDARY_MODULES), "specs": specs}


def build(report: dict, rates: dict, checkpoint: str, primary_labels: list[str]) -> dict:
    specs = []
    for module, variable in PRIMARY:
        site = report["sites"].get(checkpoint, {}).get(module, {}).get(variable)
        if site is None:
            raise SystemExit(f"{checkpoint} {module} {variable}: no probe site (skipped probe?)")
        if site["slot"] not in rates.get(module, {}):
            raise SystemExit(f"{module}: necessity v2 has no control-correct prompt to rate slot {site['slot']}")
        effect, n = rates[module][site["slot"]]
        specs.append({"id": f"{SHORT[module]}_{variable}", "module": module, "variable": variable,
                      "target": variable, "slot": site["slot"], "layer": site["layer"], "rank": site["rank"],
                      "l2": site["l2"], "primary": True, "plausible_effect": effect, "necessity_n": n,
                      "probe": {k: site[k] for k in ("selectivity", "accuracy", "lo", "control_accuracy",
                                                     "n_train")}})
    return {**plan_header(SCHEMA, checkpoint, primary_labels, len(specs) * len(CONTROLS) * len(primary_labels)),
            "specs": specs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("single", "multislot", "paths"), default="single")
    ap.add_argument("--probe-report", type=Path, help="the probe report (single and multislot)")
    ap.add_argument("--necessity", type=Path, required=True, help="the necessity v2 run directory")
    ap.add_argument("--capture", type=Path, required=True, help="the capture whose checkpoints the probes read")
    ap.add_argument("--checkpoint", required=True, help="the label whose probe sites and necessity rates are used")
    ap.add_argument("--primary", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    if not re.fullmatch(r"[\w.-]+", args.checkpoint):
        raise SystemExit(f"{args.checkpoint}: not a run label")
    # The necessity outcomes must be the site checkpoint's, by the checkpoint digest both runs recorded.
    necessity = json.loads((args.necessity / "summary.json").read_text())["checkpoints"]
    capture = json.loads((args.capture / "manifest.json").read_text())["checkpoints"]
    if args.checkpoint not in necessity or necessity[args.checkpoint]["sha256"] != capture[args.checkpoint]["sha256"]:
        raise SystemExit(f"{args.checkpoint}: necessity v2 did not run the capture's checkpoint")
    outcomes = args.necessity / f"outcomes_{args.checkpoint}.jsonl"
    if args.kind == "paths":
        plan = build_paths(condition_rates(outcomes, "foreign"), condition_rates(outcomes, "no_think"),
                           args.checkpoint, args.primary)
    elif args.probe_report is None:
        ap.error("--probe-report is required for the single and multislot specs")
    elif args.kind == "multislot":
        plan = build_multislot(json.loads(args.probe_report.read_text()), condition_rates(outcomes, "foreign"),
                               args.checkpoint, args.primary)
    else:
        plan = build(json.loads(args.probe_report.read_text()), foreign_slot_rates(outcomes), args.checkpoint,
                     args.primary)
    plan["inputs"] = {
        "probe_report": None if args.probe_report is None else
        {"path": str(args.probe_report), "sha256": sha256_file(args.probe_report)},
        "necessity": {"path": str(outcomes), "sha256": sha256_file(outcomes),
                      "summary_sha256": sha256_file(args.necessity / "summary.json"),
                      "checkpoint_sha256": necessity[args.checkpoint]["sha256"]},
        "capture_manifest_sha256": sha256_file(args.capture / "manifest.json")}
    args.out.write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
