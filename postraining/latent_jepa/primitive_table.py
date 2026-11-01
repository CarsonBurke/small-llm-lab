"""The frozen policy on every small-integer operation, and how often the training split poses one (CUDA; queue through mlq).

Reading: NOTES.md 2026-11-01, after 16023."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .build_step_bank import is_table_holdout
from .chain_ceiling import Op, ask, parse, read_answer, show

RANGE = range(-9, 10)


def table() -> list[tuple[str, Fraction, str]]:
    rows = []
    for a in RANGE:
        for b in RANGE:
            x, y = Fraction(a), Fraction(b)
            rows += [(show(Op(o, x, y)), v, o) for o, v in (("+", x + y), ("-", x - y), ("*", x * y))]
            if b:
                rows.append((show(Op("/", x, y)), x / y, "/"))
    return rows


def main(argv=None):
    import torch

    from .env import TextEnv, load_pretrained
    from .think_necessity import policy_at

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    args.think_slots = 0
    actor, _, decoder, *_, digest = policy_at(pre, "table", str(args.checkpoint), args, device)
    rows = table()
    got = ask(env, actor, decoder, [q for q, _, _ in rows])
    right = np.array([read_answer(a) == v for a, (_, v, _) in zip(got, rows)])
    ops = np.array([o for _, _, o in rows])
    train = env.train.questions
    one_op = sum(isinstance(t := parse(q), Op) and isinstance(t.left, Fraction) and isinstance(t.right, Fraction) for q in train)
    small = sum(isinstance(t := parse(q), Op) and isinstance(t.left, Fraction) and isinstance(t.right, Fraction) and abs(t.left) < 10 and abs(t.right) < 10 and t.left.denominator == 1 and t.right.denominator == 1 for q in train)
    held = np.array([is_table_holdout(q) for q, _, _ in rows])
    known = set(train)
    seen = np.array([q in known for q, _, _ in rows])
    summary = {"schema": "latent_primitive_table/v1", "sha256": digest, "train_prompts": len(train), "train_one_op": one_op, "train_small_int_one_op": small,
               "table_in_train": seen.mean(), "by_op": {o: right[ops == o].mean() for o in "+-*/"},
               "table_holdout": right[held].mean(), "table_holdout_size": int(held.sum()), "table_rest": right[~held].mean(),
               "holdout_by_op": {o: right[held & (ops == o)].mean() for o in "+-*/"}, "rest_by_op": {o: right[~held & (ops == o)].mean() for o in "+-*/"},
               "in_train": right[seen].mean() if seen.any() else None, "not_in_train": right[~seen].mean(),
               "top_answers": {o: __import__("collections").Counter(str(a) for a, x in zip(got, ops) if x == o).most_common(8) for o in "+-*/"},
               "examples": [(q, str(a), show(v)) for (q, v, _), a in list(zip(rows, got))[::97]]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, default=float))


if __name__ == "__main__":
    main()
