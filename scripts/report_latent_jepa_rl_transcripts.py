"""Decoded answers of several latent / token RL checkpoints on the same dev
prompts, from saved per-prompt outcomes only (``outcomes_dev_iter{N}.jsonl``:
module, question, target, decoded answer, reward). No model runs.

Every ``--arm LABEL=RUN_DIR:ITER`` must hold the identical panel (same
prompts in the same order). Reported:

- per arm: accuracy, and against its ``--parent`` arm the prompts fixed
  (parent wrong, arm right) and broken (parent right, arm wrong);
- a fixed sample: the first ``--per-module`` prompts of every module in
  panel order (the panel's own seeded draw order, so no selection on
  outcomes);
- per arm with a parent, up to ``--per-module`` fixed and broken prompts per
  module, drawn with ``--seed``, so the failure and success modes are read
  from transcripts, not inferred.

    python scripts/report_latent_jepa_rl_transcripts.py --out postraining/runs/NAME \\
        --arm token_parent=RUN:0 --arm token_final=RUN:12000 --parent token_final=token_parent ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

KEYS = ("module", "question", "target")


def parse_arm(text: str) -> tuple[str, Path, int]:
    label, rest = text.split("=", 1)
    run, it = rest.rsplit(":", 1)
    return label, Path(run), int(it)


def load(run: Path, it: int) -> tuple[list[dict], str]:
    path = run / f"outcomes_dev_iter{it}.jsonl"
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()], hashlib.sha256(raw).hexdigest()


def cell(row: dict) -> str:
    answer = "∅ (no answer)" if row["answer"] is None else f"`{row['answer']}`"
    return ("✓ " if row["reward"] == 1 else "✗ ") + answer.replace("|", "\\|")


def table(indices, panel, arms) -> list[str]:
    lines = ["| module | question | gold | " + " | ".join(arms) + " |",
             "|---|---|---|" + "---|" * len(arms)]
    for i in indices:
        p = panel[i]
        q = p["question"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {p['module'].split('__')[-1]} | {q} | `{p['target']}` | "
                     + " | ".join(cell(rows[i]) for rows in arms.values()) + " |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=RUN_DIR:ITER")
    ap.add_argument("--parent", action="append", default=[], help="ARM=PARENT_ARM")
    ap.add_argument("--per-module", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    specs = [parse_arm(a) for a in args.arm]
    arms, sources = {}, {}
    for label, run, it in specs:
        if label in arms:
            ap.error(f"duplicate arm {label}")
        arms[label], digest = load(run, it)
        sources[label] = {"run": str(run.resolve()), "iteration": it, "outcomes_sha256": digest}
    panel = next(iter(arms.values()))
    for label, rows in arms.items():
        if len(rows) != len(panel) or any(any(r[k] != p[k] for k in KEYS) for r, p in zip(rows, panel)):
            raise SystemExit(f"{label}: not the same dev panel")
    parents = dict(p.split("=", 1) for p in args.parent)
    for arm, parent in parents.items():
        if arm not in arms or parent not in arms:
            ap.error(f"unknown arm in --parent {arm}={parent}")
    modules = np.array([p["module"] for p in panel])
    rewards = {label: np.array([r["reward"] for r in rows]) for label, rows in arms.items()}
    summary = {"panel": {"prompts": len(panel), "modules": len(set(modules))}, "sources": sources, "arms": {}}
    for label in arms:
        out = {"accuracy": float(rewards[label].mean()),
               "no_answer": float(np.mean([r["answer"] is None for r in arms[label]]))}
        if label in parents:
            base = rewards[parents[label]]
            out |= {"parent": parents[label], "fixed": int(((base == 0) & (rewards[label] == 1)).sum()),
                    "broken": int(((base == 1) & (rewards[label] == 0)).sum()),
                    "parent_wrong": int((base == 0).sum()), "parent_right": int((base == 1).sum())}
            out["fixed_fraction_of_parent_wrong"] = out["fixed"] / max(1, out["parent_wrong"])
            out["broken_fraction_of_parent_right"] = out["broken"] / max(1, out["parent_right"])
        summary["arms"][label] = out
    order = sorted(set(modules))
    fixed_sample = [i for m in order for i in np.flatnonzero(modules == m)[: args.per_module]]
    lines = ["# Decoded dev transcripts on matched prompts", "",
             f"Panel: {len(panel)} dev prompts, {len(order)} modules, identical in every arm. "
             "Read from saved per-prompt outcomes; no model was run.", "",
             "| arm | run @ iteration | accuracy % | no answer % | vs parent: fixed / broken | "
             "fixed % of parent-wrong | broken % of parent-right |", "|---|---|---:|---:|---|---:|---:|"]
    for label, out in summary["arms"].items():
        s = sources[label]
        rel = (f"{out['fixed']} / {out['broken']} (vs {out['parent']}) | {100 * out['fixed_fraction_of_parent_wrong']:.2f} | "
               f"{100 * out['broken_fraction_of_parent_right']:.2f}") if "parent" in out else "— | — | —"
        lines.append(f"| {label} | {Path(s['run']).name} @ {s['iteration']} | {100 * out['accuracy']:.2f} | "
                     f"{100 * out['no_answer']:.2f} | {rel} |")
    lines += ["", f"## Fixed sample: the first {args.per_module} prompts of every module (panel order)", "",
              *table(fixed_sample, panel, arms)]
    rng = np.random.default_rng(args.seed)
    for arm, parent in parents.items():
        for kind, mask in (("broken", (rewards[parent] == 1) & (rewards[arm] == 0)),
                           ("fixed", (rewards[parent] == 0) & (rewards[arm] == 1))):
            picks = []
            for m in order:
                rows = np.flatnonzero(mask & (modules == m))
                picks += sorted(rng.choice(rows, min(args.per_module, len(rows)), replace=False).tolist())
            lines += ["", f"## {arm}: prompts {kind} relative to {parent} "
                          f"({int(mask.sum())} in total; up to {args.per_module} per module, seed {args.seed})", ""]
            lines += table(picks, panel, arms) if picks else ["None."]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "transcripts.md").write_text("\n".join(lines) + "\n")
    (args.out / "transcripts_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.out / "transcripts.md")


if __name__ == "__main__":
    main()
