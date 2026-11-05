"""What could block thinking be worth, at the primitives this policy already has (CUDA; queue through mlq)?

An expression question is reduced one operation at a time, leftmost innermost first, by asking the frozen K = 0 policy
each step as its own question and substituting its answer. A scheduler it does not have to learn, with its own arithmetic
and no training: the chain's accuracy minus direct accuracy on the same prompts is what perfect control over steps would
give at these weights. Each step under gold earlier steps locates the weak primitive. Reading rule: NOTES.md 2026-11-01."""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

EXPRESSION_MODULES = ("arithmetic__add_sub_multiple", "arithmetic__mixed", "arithmetic__mul_div_multiple")
PREFIX = re.compile(r"^(calculate|what is the value of|what is|evaluate|work out|compute|determine)\s+", re.I)
LITERAL = re.compile(r"^-?\d+(\.\d+)?(/\d+)?$")
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2}


@dataclass(frozen=True)
class Op:
    op: str
    left: "Op | Fraction"
    right: "Op | Fraction"


def _node(n) -> Op | Fraction:
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return Fraction(str(n.value))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        inner = _node(n.operand)
        if isinstance(inner, Fraction):
            return -inner if isinstance(n.op, ast.USub) else inner
        return Op("-", Fraction(0), inner) if isinstance(n.op, ast.USub) else inner
    if isinstance(n, ast.BinOp) and type(n.op) in OPS:
        return Op(OPS[type(n.op)], _node(n.left), _node(n.right))
    raise ValueError("not arithmetic")


def parse(question: str) -> Op | Fraction | None:
    """The question's expression tree, None if it isn't a plain arithmetic expression."""
    text = PREFIX.sub("", question.strip()).rstrip(".?").strip()
    try:
        return _node(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError):
        return None


def evaluate(e: Op | Fraction) -> Fraction:
    if isinstance(e, Fraction):
        return e
    a, b = evaluate(e.left), evaluate(e.right)
    return {"+": a + b, "-": a - b, "*": a * b}[e.op] if e.op != "/" else a / b


def show_value(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def show(e: Op | Fraction, top: bool = True) -> str:
    """Corpus-style text: "1 + -3" and "(-6)/9*2", a fraction inside an expression bracketed."""
    if isinstance(e, Fraction):
        return show_value(e) if top or e.denominator == 1 else f"({show_value(e)})"
    def side(x, right):
        s = show(x, False)
        if e.op in "*/" and isinstance(x, Fraction) and x < 0 and x.denominator == 1:
            return f"({s})"
        tight = isinstance(x, Op) and (PRECEDENCE[x.op] < PRECEDENCE[e.op] or (right and PRECEDENCE[x.op] == PRECEDENCE[e.op]))
        return f"({s})" if tight else s
    gap = " " if e.op in "+-" else ""
    return f"{side(e.left, False)}{gap}{e.op}{gap}{side(e.right, True)}"


def next_step(e: Op) -> Op:
    """The leftmost innermost operation on two numbers."""
    if not isinstance(e.left, Fraction):
        return next_step(e.left)
    if not isinstance(e.right, Fraction):
        return next_step(e.right)
    return e


def substitute(e: Op | Fraction, value: Fraction) -> Op | Fraction:
    """``e`` with ``next_step(e)`` replaced by ``value``."""
    if not isinstance(e.left, Fraction):
        return Op(e.op, substitute(e.left, value), e.right)
    if not isinstance(e.right, Fraction):
        return Op(e.op, e.left, substitute(e.right, value))
    return value


def read_answer(answer: str | None) -> Fraction | None:
    if answer is None or not LITERAL.match(answer.strip()):
        return None
    try:
        return Fraction(answer.strip())
    except ZeroDivisionError:
        return None


def verified(question: str, target: str) -> Op | None:
    """The tree of a question whose own evaluation equals its corpus answer, with at least one operation."""
    tree = parse(question)
    gold = read_answer(target)
    if not isinstance(tree, Op) or gold is None:
        return None
    try:
        return tree if evaluate(tree) == gold else None
    except ZeroDivisionError:
        return None


def ask(env, actor, decoder, questions: list[str]) -> list[str | None]:
    """The policy's deterministic answers, batched as the bench's."""
    import pandas as pd
    from .text import Episodes

    out = []
    for at in range(0, len(questions), 256):
        part = questions[at:at + 256]
        frame = pd.DataFrame({"question": part, "answer": ["0"] * len(part), "module": ["chain"] * len(part), "gradable": [True] * len(part)})
        out += env.rollout(actor, decoder, Episodes.from_frame(env.corpus.vocab, frame)).answers
    return out


def run_panel(env, actor, decoder, rows: list[dict]) -> dict:
    trees = [verified(r["question"], r["target"]) for r in rows]
    kept = [(r, t) for r, t in zip(rows, trees) if t is not None]
    direct_now = ask(env, actor, decoder, [r["question"] for r, _ in kept])
    state: list = [t for _, t in kept]
    gold_state: list = [t for _, t in kept]
    steps = [0] * len(kept)
    step_right, step_at = [], []
    while True:
        # Self-fed: each live chain's current step goes to the policy; a bad reading or a zero division ends it wrong.
        live = [i for i, s in enumerate(state) if isinstance(s, Op)]
        gold_live = [i for i, s in enumerate(gold_state) if isinstance(s, Op)]
        if not live and not gold_live:
            break
        got = ask(env, actor, decoder, [show(next_step(state[i])) for i in live])
        for i, a in zip(live, got):
            value = read_answer(a)
            state[i] = substitute(state[i], value) if value is not None else None
            steps[i] += 1
        got = ask(env, actor, decoder, [show(next_step(gold_state[i])) for i in gold_live])
        for i, a in zip(gold_live, got):
            step = next_step(gold_state[i])
            truth = evaluate(step)
            step_right.append(read_answer(a) == truth)
            step_at.append(i)
            gold_state[i] = substitute(gold_state[i], truth)
    chain = np.array([isinstance(s, Fraction) and s == evaluate(t) for s, (_, t) in zip(state, kept)], float)
    direct = np.array([r["reward"] > .5 for r, _ in kept], float)
    per_prompt = np.ones(len(kept))
    ops = np.zeros(len(kept))
    for i, right in zip(step_at, step_right):
        per_prompt[i] *= right
        ops[i] += 1
    return {"chain": chain, "direct": direct, "all_gold_steps": per_prompt, "ops": ops, "step_right": np.array(step_right, float),
            "kept": len(kept), "seen": len(rows), "direct_reproduced": float(np.mean([(read_answer(a) == read_answer(r["target"])) == (r["reward"] > .5) for a, (r, _) in zip(direct_now, kept)])),
            "questions": [r["question"] for r, _ in kept]}


def main(argv=None):
    import torch

    from .env import TextEnv, load_pretrained
    from .think_necessity import policy_at

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="the checkpoint's run, for its panels and recorded direct outcomes")
    ap.add_argument("--dev-iter", type=int, required=True)
    ap.add_argument("--panels", nargs="+", choices=("dev", "sealed"), required=True)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    args.think_slots = 0
    actor, _, decoder, *_, digest = policy_at(pre, "chain", str(args.checkpoint), args, device)
    rng = np.random.default_rng(0)
    summary = {"schema": "latent_chain_ceiling/v1", "sha256": digest, "panels": {}}
    for panel in args.panels:
        name = f"outcomes_dev_iter{args.dev_iter}.jsonl" if panel == "dev" else "outcomes_sealed.jsonl"
        rows = [json.loads(l) for l in open(args.run / name)]
        summary["panels"][panel] = {}
        pooled = []
        for module in EXPRESSION_MODULES:
            r = run_panel(env, actor, decoder, [x for x in rows if x["module"] == module])
            d = r["chain"] - r["direct"]
            pooled.append(d)
            boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            summary["panels"][panel][module] = {
                "seen": r["seen"], "kept": r["kept"], "direct": r["direct"].mean(), "chain": r["chain"].mean(), "chain_minus_direct": d.mean(),
                "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "all_gold_steps": r["all_gold_steps"].mean(),
                "step_accuracy": r["step_right"].mean(), "mean_ops": r["ops"].mean(), "direct_reproduced": r["direct_reproduced"],
                "by_ops": {str(int(k)): {"n": int((r["ops"] == k).sum()), "direct": r["direct"][r["ops"] == k].mean(), "chain": r["chain"][r["ops"] == k].mean()} for k in np.unique(r["ops"])}}
        d = np.concatenate(pooled)
        boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        summary["panels"][panel]["pooled"] = {"chain_minus_direct": d.mean(), "ci": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "n": len(d)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, default=float))


if __name__ == "__main__":
    main()
