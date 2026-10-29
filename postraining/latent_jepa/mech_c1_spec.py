"""C1's pre-registered spec, built mechanically from the probe report and the
necessity v2 outcomes (docs/latent_jepa_thought_mechanism_plan_20261029.md
§5.3a). CPU only; reads JSON, runs no model.

For each primary interchange (``PRIMARY``) on the site checkpoint:
- the site, rank and L2 are the probe report's pre-registered site rule
  (``mech_probe_report.site``) for the variable's own probe target;
- the plausible effect is necessity v2's single-slot foreign-swap change
  rate at that site's slot: among the prompts the checkpoint answers correctly
  in the control run, the share whose deterministic answer changes when slot
  s's thought is a foreign prompt's. It is a **lenient ceiling**, not a
  forecast: the foreign donors are mostly other modules' prompts (a larger
  perturbation than a within-module rank-r swap), any change counts (the
  exact counterfactual is a subset), and it is a point estimate on 42-255
  prompts. ``mech_causal`` labels a spec underpowered, at the job's actual N,
  when even this ceiling minus the control rate p0 is below the MDE. So
  "underpowered" is a firm label, and its absence does not mean adequately
  powered.

The Holm family is every primary spec times both controls (random subspace,
matched magnitude) times the primary checkpoints; the MDE convention is the
exact McNemar test at alpha / family (Holm's first step), power 0.8, control
rate ``P0``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .mech_causal import CONTROLS, SPEC_SCHEMA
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
    family = len(specs) * len(CONTROLS) * len(primary_labels)
    return {"schema": SCHEMA, "site_checkpoint": checkpoint, "primary_labels": primary_labels,
            "holm_family": family, "familywise_alpha": ALPHA,
            "mde": {"p0": P0, "alpha": ALPHA / family, "power": POWER}, "specs": specs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-report", type=Path, required=True)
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
    plan = build(json.loads(args.probe_report.read_text()), foreign_slot_rates(outcomes), args.checkpoint,
                 args.primary)
    plan["inputs"] = {
        "probe_report": {"path": str(args.probe_report), "sha256": sha256_file(args.probe_report)},
        "necessity": {"path": str(outcomes), "sha256": sha256_file(outcomes),
                      "summary_sha256": sha256_file(args.necessity / "summary.json"),
                      "checkpoint_sha256": necessity[args.checkpoint]["sha256"]},
        "capture_manifest_sha256": sha256_file(args.capture / "manifest.json")}
    args.out.write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
