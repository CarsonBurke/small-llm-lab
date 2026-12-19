"""The behavioural layer of the thought-mechanism study
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §4.0). CPU only; reads
the runs' bench outcomes, runs no model.

For every dev bench iteration of each run (``outcomes_dev_iter{N}.jsonl``:
the deterministic answer and the bench's policy draws per prompt), each wrong
answer of a focus module is classified by which algorithm's output it equals
exactly: a candidate role from ``mech_variables`` (a frontier intermediate,
an off-by-one place, the opposite direction, an operand echo, ...), the
first matching role in the problem's candidate order. Sort answers also get
structural classes: a duplicated element, a wrong length, a permutation of
the elements in the wrong order.

Chance: the same classification of answers that are not this prompt's: each
wrong answer swapped for a random wrong answer of another prompt of the same
module, ``NULL_DRAWS`` times. A role that wrong answers hit
more often than the swapped answers do is a property of the computation on
that prompt, not of the answer prior.

Only dev outcomes are read: the sealed panel is never used for mechanism
work. Outputs (``--out-dir`` must not exist): ``classes.parquet`` (one row
per run, iteration, module, answer kind and class: count, rate among wrong
answers, chance rate) and ``manifest.json`` (input files and their sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from . import mech_variables as MV

SCHEMA = "latent_jepa_mech_behaviour/v1"
NULL_DRAWS = 20
ITER = re.compile(r"outcomes_dev_iter(\d+)\.jsonl")


def sort_structure(p: MV.Problem, answer: str) -> str | None:
    items = [t.strip() for t in answer.split(",")]
    try:
        values = [Fraction(t) for t in items]
    except (ValueError, ZeroDivisionError):
        return "unparsable_list"
    if len(set(values)) < len(values):
        return "duplicate"
    if len(items) != p.variables["n"]:
        return "wrong_length"
    if sorted(values) == sorted(Fraction(t) for t in p.variables["items"]):
        return "wrong_order"
    return "foreign_element"


def classify(p: MV.Problem, answer: str | None) -> str:
    if answer is None:
        return "unparsed"
    if answer == p.answer:
        return "correct"
    for role, values in p.candidates.items():
        if role != "target" and answer in values:
            return role
    if p.module == "comparison__sort":
        return sort_structure(p, answer) or "other"
    return "other"


def tally(problems: list[MV.Problem], answers: list[str | None], prompt_ids: list[int],
          rng: np.random.Generator) -> list[dict]:
    """Class counts among the wrong answers, with the chance rate: each wrong
    answer replaced by a random wrong answer of another prompt."""
    classes = [classify(p, a) for p, a in zip(problems, answers)]
    wrong = np.array([i for i, c in enumerate(classes) if c != "correct"], dtype=np.int64)
    observed = Counter(classes[i] for i in wrong)
    chance = Counter()
    owners = np.asarray(prompt_ids)[wrong] if len(wrong) else np.zeros(0, np.int64)
    if len(set(owners.tolist())) > 1:
        for _ in range(NULL_DRAWS):
            for i, owner in zip(wrong, owners):
                while True:
                    j = wrong[rng.integers(len(wrong))]
                    if prompt_ids[j] != owner:
                        break
                chance[classify(problems[i], answers[j])] += 1
    total_chance = sum(chance.values())
    return [{"class": c, "count": observed.get(c, 0), "wrong": len(wrong), "answers": len(answers),
             "rate": observed.get(c, 0) / len(wrong) if len(wrong) else float("nan"),
             "chance_rate": chance.get(c, 0) / total_chance if total_chance else float("nan")}
            for c in sorted(set(observed) | set(chance))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=run directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    runs = [tuple(r.split("=", 1)) for r in args.run]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows, inputs = [], {}
    for label, root in runs:
        files = sorted((f for f in Path(root).glob("outcomes_dev_iter*.jsonl")),
                       key=lambda f: int(ITER.fullmatch(f.name).group(1)))
        for f in files:
            iteration = int(ITER.fullmatch(f.name).group(1))
            inputs[f"{label}/{f.name}"] = {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            with open(f) as fh:
                records = [json.loads(line) for line in fh]
            for module in MV.FOCUS_MODULES:
                recs = [r for r in records if r["module"] == module]
                problems = [MV.parse(module, r["question"]) for r in recs]
                if any(p.answer != r["target"] for p, r in zip(problems, recs)):
                    raise SystemExit(f"{f}: a parse disagrees with the gold answer")
                rng = np.random.default_rng([args.seed, iteration, MV.FOCUS_MODULES.index(module)])
                kinds = {"deterministic": (problems, [r["answer"] for r in recs], list(range(len(recs))))}
                draws = len(recs[0]["sampled_answers"])
                kinds["sampled"] = ([p for p in problems for _ in range(draws)],
                                    [a for r in recs for a in r["sampled_answers"]],
                                    [i for i in range(len(recs)) for _ in range(draws)])
                for kind, (ps, answers, ids) in kinds.items():
                    for t in tally(ps, answers, ids, rng):
                        rows.append({"run": label, "iteration": iteration, "module": module, "kind": kind, **t})
        print(f"{label}: {len(files)} bench iterations", flush=True)
    pd.DataFrame(rows).to_parquet(args.out_dir / "classes.parquet")
    (args.out_dir / "manifest.json").write_text(json.dumps(
        {"schema": SCHEMA, "runs": dict(runs), "inputs": inputs, "seed": args.seed, "null_draws": NULL_DRAWS},
        indent=2))


if __name__ == "__main__":
    main()
