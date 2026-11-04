"""Endpoints of the continuous-thought runs
(docs/latent_thought_carry_protocol_20261027.md, amended 2026-10-28).

Reads a ``thought_eval`` run's per-prompt outcomes
(``outcomes_<label>_k<K>[_<ablation>].jsonl``, one fixed dev panel) and
reports paired contrasts with a module-stratified prompt-bootstrap CI95:

- the endpoint: ``carry - pause`` at the trained slot count;
- each arm against ``none`` at 0 slots (the continued token model), and the
  parent against ``none``;
- each slot arm's slot-count curve against its own K = 2;
- each carry ablation against the clean chain at the trained count;
- the endpoint per module.

With ``--pretrain label=RUN`` it adds each pretraining run's final matched
held-out bpb (``paired/``, the same text under every slot count) and the
carry's chain telemetry. Analysis only: no model runs.

    python scripts/analyze_latent_jepa_thought.py --eval postraining/runs/<eval> \\
        --pretrain none=RUN --pretrain pause=RUN --pretrain carry=RUN --out postraining/runs/<name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_latent_jepa_rl_onepass import contrast  # noqa: E402

SCHEMA = "token_thought_eval/v2"
ABLATIONS = ("zero", "mean", "foreign")


def outcomes(run: Path, name: str) -> list[dict]:
    path = run / f"outcomes_{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path}: missing")
    return [json.loads(line) for line in open(path)]


def rewards(rows: list[dict]) -> np.ndarray:
    return np.array([r["reward"] for r in rows], dtype=np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, required=True, help="the thought_eval run directory")
    ap.add_argument("--pretrain", action="append", default=[], help="label=pretraining run directory")
    ap.add_argument("--trained-slots", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    contract = json.loads((args.eval / "manifest.json").read_text())["contract"]
    if contract.get("schema") != SCHEMA:
        raise SystemExit(f"{args.eval}: not a {SCHEMA} evaluation")
    labels, slots, k = list(contract["checkpoints"]), contract["slots"], args.trained_slots
    for need in ("none", "pause", "carry"):
        if need not in labels:
            raise SystemExit(f"{args.eval}: no '{need}' checkpoint")
    if k not in slots or 0 not in slots:
        raise SystemExit(f"{args.eval}: slot counts {slots} lack 0 or the trained {k}")
    base = outcomes(args.eval, "none_k0")
    modules = np.array([r["module"] for r in base])
    questions = [r["question"] for r in base]

    def load(name: str) -> np.ndarray:
        rows = outcomes(args.eval, name)
        if [r["question"] for r in rows] != questions:
            raise SystemExit(f"{name}: a different panel")
        return rewards(rows)

    def versus(a: str, b: str, seed: int) -> dict:
        return {"a": a, "b": b, "a_pct": 100 * float(load(a).mean()), "b_pct": 100 * float(load(b).mean()),
                **contrast(load(a) - load(b), modules, args.reps, seed)}

    report = {"eval": str(args.eval.resolve()), "panel_prompts": len(base), "trained_slots": k,
              "endpoint": versus(f"carry_k{k}", f"pause_k{k}", 0),
              "against_none": [versus(f"{label}_k{n}", "none_k0", 1)
                               for label in labels if label != "none"
                               for n in ([0] if label == "parent" else [0, k])],
              "slot_curves": {label: [versus(f"{label}_k{n}", f"{label}_k2", 2) for n in slots if n != 2]
                              for label in labels if label != "parent" and 2 in slots},
              "ablations": {label: [versus(f"{label}_k{k}_{a}", f"{label}_k{k}", 3) for a in ABLATIONS]
                            for label, c in contract["checkpoints"].items() if c["token"].get("thought")}}
    diff = load(f"carry_k{k}") - load(f"pause_k{k}")
    report["endpoint_by_module"] = {m: {"carry_pct": 100 * float(load(f"carry_k{k}")[modules == m].mean()),
                                        "pause_pct": 100 * float(load(f"pause_k{k}")[modules == m].mean()),
                                        **contrast(diff[modules == m], modules[modules == m], args.reps, 4)}
                                    for m in sorted(set(modules))}
    chain = [json.loads(line) for line in open(args.eval / "metrics.jsonl")]
    report["chain"] = {row["kind"]: {t: v for t, v in row.items() if t.startswith("chain/")}
                       for row in chain if any(t.startswith("chain/") for t in row)}
    pretrain = {}
    for item in args.pretrain:
        label, path = item.split("=", 1)
        rows = [json.loads(line) for line in open(Path(path) / "metrics.jsonl")]
        final = max(r["step"] for r in rows)
        last = {r["kind"]: r for r in rows if r["step"] == final}
        if "paired" not in last or "train" not in last:
            raise SystemExit(f"{path}: no final paired validation or train row")
        pretrain[label] = {"step": final, **{f"paired/{t}": v for t, v in last["paired"].items() if t.startswith("bpb")},
                           **{f"train/{t}": last["train"][t] for t in ("carry_norm", "carry_grad_norm")
                              if t in last["train"]}}
    report["pretrain"] = pretrain
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))

    def line(c: dict) -> str:
        lo, hi = c["ci95_pp"]
        return (f"| {c['a']} | {c['b']} | {c['a_pct']:.2f} | {c['b_pct']:.2f} | {c['mean_pp']:+.2f} "
                f"[{lo:+.2f}, {hi:+.2f}] | {c['improved']} / {c['worsened']} |")

    head = "| a | b | a % | b % | a - b pp [CI95] | a better / worse |\n|---|---|---:|---:|---|---|"
    md = [f"# Continuous thought: endpoints\n\nPanel: {len(base)} dev prompts. Trained slots: {k}. "
          "CI95: module-stratified prompt bootstrap (panel sampling only; one training seed per arm).\n",
          "## Endpoint\n", head, line(report["endpoint"]), "\n## Against the continued token model\n", head,
          *map(line, report["against_none"])]
    for label, curve in report["slot_curves"].items():
        md += [f"\n## Slot curve: {label} (against its own K = 2)\n", head, *map(line, curve)]
    for label, rows in report["ablations"].items():
        md += [f"\n## Ablations: {label} at K = {k}\n", head, *map(line, rows)]
    md += ["\n## Endpoint by module\n", "| module | carry % | pause % | pp [CI95] |", "|---|---:|---:|---|"]
    md += [f"| {m} | {v['carry_pct']:.1f} | {v['pause_pct']:.1f} | {v['mean_pp']:+.2f} "
           f"[{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] |" for m, v in report["endpoint_by_module"].items()]
    if pretrain:
        keys = sorted({t for v in pretrain.values() for t in v if t != "step"})
        md += ["\n## Pretraining, final step\n", "| run | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
        md += [f"| {label} | " + " | ".join(f"{v[t]:.4f}" if t in v else "" for t in keys) + " |"
               for label, v in pretrain.items()]
    if report["chain"]:
        md += ["\n## Chain telemetry\n", "```", json.dumps(report["chain"], indent=1), "```"]
    (args.out / "report.md").write_text("\n".join(md) + "\n")
    print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
