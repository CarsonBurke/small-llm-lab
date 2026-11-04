"""Single arithmetic steps derived from the training split's own expression questions, as a versioned bank.

Every reduction step of every training expression (``chain_ceiling``), with gold earlier steps, as a question and its
exact answer. Dropped: anything whose question identity is on a held-out panel, and a fixed fifth of the small-integer
table (``is_table_holdout``), so that table's accuracy can be read on operations no bank row poses.

    python -m postraining.latent_jepa.build_step_bank --corpus DIR --out data/datasets/latent_steps_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .chain_ceiling import EXPRESSION_MODULES, Op, evaluate, next_step, show, show_value, substitute, verified
from .runs import sha256_file
from .sft_onepass import question_id

SCHEMA = "latent_step_bank/v1"


def is_table_holdout(question: str) -> bool:
    return hashlib.sha256(question.encode()).digest()[0] % 5 == 0


def steps_of(tree: Op) -> list[tuple[str, str, str]]:
    """(question, answer, operator) of each reduction step; a step dividing by zero ends the list."""
    out = []
    while isinstance(tree, Op):
        step = next_step(tree)
        value = evaluate(step)
        out.append((show(step), show_value(value), step.op))
        tree = substitute(tree, value)
    return out


def build(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    forbidden = {question_id(q) for q in frame.loc[frame["split"] != "train", "question"]}
    rows: dict[str, tuple[str, str]] = {}
    counts = Counter()
    for question, answer in frame.loc[(frame["split"] == "train") & frame["module"].isin(EXPRESSION_MODULES), ["question", "answer"]].itertuples(index=False):
        tree = verified(question, answer)
        if tree is None:
            counts["unverified_questions"] += 1
            continue
        counts["questions"] += 1
        for q, a, op in steps_of(tree):
            counts["steps"] += 1
            if question_id(q) in forbidden:
                counts["dropped_heldout"] += 1
            elif is_table_holdout(q):
                counts["dropped_table_holdout"] += 1
            else:
                rows[q] = (a, op)
    bank = pd.DataFrame({"question": sorted(rows)})
    bank["answer"] = [rows[q][0] for q in bank["question"]]
    bank["module"] = [f"step__{rows[q][1]}" for q in bank["question"]]
    bank["gradable"] = True
    counts["unique"] = len(bank)
    return bank, dict(counts) | {"by_op": bank["module"].value_counts().to_dict()}


def build_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The small-integer +, -, * table without its holdout and held-out identities: a dense test of whether exposure teaches."""
    from .primitive_table import table

    forbidden = {question_id(q) for q in frame.loc[frame["split"] != "train", "question"]}
    rows = [(q, show_value(v), f"step__{o}") for q, v, o in table() if o != "/"]
    kept = [r for r in rows if not is_table_holdout(r[0]) and question_id(r[0]) not in forbidden]
    bank = pd.DataFrame(kept, columns=["question", "answer", "module"])
    bank["gradable"] = True
    return bank, {"table": len(rows), "unique": len(bank), "dropped_heldout": sum(question_id(r[0]) in forbidden for r in rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table-only", action="store_true", help="the small-integer +, -, * table, not the expressions' steps")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    bank, counts = (build_table if args.table_only else build)(pd.read_parquet(args.corpus / "dm.parquet", columns=["module", "split", "question", "answer"]))
    bank.to_parquet(args.out / "steps.parquet", index=False)
    manifest = {"schema": SCHEMA, "corpus_manifest_sha256": sha256_file(args.corpus / "manifest.json"), "counts": counts,
                "outputs": {"steps.parquet": {"sha256": sha256_file(args.out / "steps.parquet")}}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
