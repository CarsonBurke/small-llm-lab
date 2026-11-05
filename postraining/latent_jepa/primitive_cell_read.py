"""Per-cell and per-prompt reads behind ``primitive_ce``'s aggregates (CUDA; queue through mlq). Dev and the table only.

Held-out cells can be answered through a trained cell of the same size: (-3)*(-4) through 3*4. So each cell records whether
its magnitudes' form, up to all sign changes, is held too, and whether it is trivial (an operand of 0, 1 or equal sizes)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_step_bank import steps_of
from .chain_ceiling import EXPRESSION_MODULES, ask, parse, read_answer, run_panel, verified
from .env import TextEnv, load_pretrained
from .primitive_ce import bank, held_forms, normal_form, question_form, without_held
from .primitive_table import table
from .think_necessity import policy_at


def size_form(tree) -> tuple:
    """The cell's form up to every sign: + and - by whether the sizes add or subtract, * and / by sizes alone."""
    a, b = tree.left, tree.right
    if tree.op in "+-":
        same = (a * b >= 0) == (tree.op == "+")
        return ("add" if same else "sub", *sorted((abs(a), abs(b))))
    return ("*", *sorted((abs(a), abs(b)))) if tree.op == "*" else ("/", abs(a), abs(b))


def trivial(tree) -> bool:
    a, b = abs(tree.left), abs(tree.right)
    if tree.op == "*":
        return min(a, b) <= 1
    if tree.op == "/":
        return a == 0 or b == 1 or a == b
    return min(a, b) == 0 or a == b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--outcomes", action="append", required=True, help="label=the checkpoint's dev outcomes")
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    args.think_slots = 0
    held = held_forms()
    trained = {*without_held(bank(env, args.steps)[0], held).questions, *without_held(bank(env, args.table)[0], held).questions}
    rows = table()
    trees = [parse(q) for q, _, _ in rows]
    open_sizes = {size_form(t) for t in trees if normal_form(t) not in held}
    outcomes = dict(o.split("=", 1) for o in args.outcomes)
    summary = {}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        actor, _, decoder, *_ = policy_at(pre, label, path, args, device)
        with torch.no_grad():
            got = ask(env, actor, decoder, [q for q, _, _ in rows])
            cells = [{"question": q, "op": o, "right": read_answer(a) == v, "answer": a, "held": normal_form(t) in held, "size_held": size_form(t) not in open_sizes, "trivial": trivial(t)}
                     for (q, v, o), a, t in zip(rows, got, trees)]
            prompts = [r for r in map(json.loads, open(outcomes[label])) if r["module"] in EXPRESSION_MODULES]
            r = run_panel(env, actor, decoder, prompts)
        unseen = np.array([not all(q in trained and question_form(q) not in held for q, _, _ in steps_of(verified(p["question"], p["target"]))) for p in prompts])
        with open(args.out / f"cells_{label}.jsonl", "w") as f:
            f.writelines(json.dumps(c) + "\n" for c in cells)
        with open(args.out / f"prompts_{label}.jsonl", "w") as f:
            f.writelines(json.dumps({"module": p["module"], "question": p["question"], "chain": float(c), "direct": float(d), "unseen": bool(u)}) + "\n" for p, c, d, u in zip(prompts, r["chain"], r["direct"], unseen))
        summary[label] = {"direct_reproduced": r["direct_reproduced"], "n": len(prompts), "unseen_n": int(unseen.sum())}
        print(label, json.dumps(summary[label]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
