"""Is a small-integer result in the state before the answer, whether or not the answer says it (CUDA; queue through mlq)?

Each checkpoint on the + - * table: emitted accuracy, and closed-form ridge from the state at the first answer action
to each operand and to the result, fit on the table outside its hash holdout and read on the holdout, with a null fit on
permuted targets. Operands readable and the result not: no computation at this state. Result readable far beyond the
answer: the content is there and the path to the answer loses it. A linear read of a + b can pass from numeric operand
codes alone, so a * b is the test of computation. Reading rule: NOTES.md 2026-11-01."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .build_step_bank import is_table_holdout
from .chain_ceiling import Op, read_answer, show
from .telemetry import host_budget, host_stage

RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def cells() -> list[tuple[str, str, int, int, int]]:
    out = []
    for o, f in (("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)):
        for a in range(-9, 10):
            for b in range(-9, 10):
                out.append((show(Op(o, Fraction(a), Fraction(b))), o, a, b, f(a, b)))
    return out


def ridge_reads(x: torch.Tensor, y: torch.Tensor, fit: torch.Tensor, rng) -> list[dict]:
    """For each target column of ``y`` (cells, targets), holdout R^2 and rounding accuracy at the ridge a 5-fold split of
    the fit cells picks, on ``x``'s device. One eigendecomposition of the dual per fold serves every ridge and target;
    a fold's Gram matrix depends on neither. Float64 because parity with the direct solves is tested there."""
    x, y = x.double(), y.to(x)
    z = (x - x[fit].mean(0)) / (x[fit].std(0, correction=0) + 1e-6)
    lams = z.new_tensor(RIDGES)[:, None, None]

    def predict(train, test):
        """(ridges, test cells, targets)."""
        a = z[train]
        values, q = torch.linalg.eigh(a @ a.T)
        mean = y[train].mean(0)
        return z[test] @ a.T @ q @ ((q.T @ (y[train] - mean)) / (values[None, :, None] + lams * len(train))) + mean

    idx = fit.nonzero().squeeze(1)
    folds = torch.as_tensor(rng.permutation(len(idx)) % 5, device=x.device)
    scores = z.new_zeros(len(RIDGES), y.shape[1])
    for k in range(5):
        train, test = idx[folds != k], idx[folds == k]
        scores += (predict(train, test) - y[test]).square().sum(1)
    chosen = scores.argmin(0)
    pred = predict(idx, (~fit).nonzero().squeeze(1))[chosen, :, torch.arange(y.shape[1], device=x.device)].T
    truth = y[~fit]
    r2 = 1 - (pred - truth).square().sum(0) / (truth - truth.mean(0)).square().sum(0)
    rounded = (pred.round() == truth).double().mean(0)
    return [{"r2": float(r2[t]), "rounded": float(rounded[t]), "ridge": RIDGES[int(chosen[t])]} for t in range(y.shape[1])]


def probe(pre, env, device, args, spec: str) -> dict:
    from .rl import latent_policy
    from .text import Episodes
    from .think_necessity import policy_at

    label, path = spec.split("=", 1)
    args.think_slots = 0
    host = {}
    with host_stage(host, "load_policy"):
        actor, std, decoder, *_, digest = policy_at(pre, label, path, args, device)
    table = cells()
    frame = pd.DataFrame({"question": [c[0] for c in table], "answer": ["0"] * len(table), "module": ["table"] * len(table), "gradable": [True] * len(table)})
    episodes, states, answers = Episodes.from_frame(env.corpus.vocab, frame), [], []
    with host_stage(host, "rollout"), torch.no_grad():
        for at in range(0, len(table), 256):
            ro = env.rollout(actor, decoder, episodes.select(np.arange(at, min(at + 256, len(table)))))
            answers += ro.answers
            states.append(latent_policy(actor, std, ro, states=True)[2][:, 0].float())
    x = torch.cat(states).double()
    ops = np.array([c[1] for c in table])
    a, b, result = (torch.tensor([c[i] for c in table], device=device, dtype=torch.float64) for i in (2, 3, 4))
    held = torch.tensor([is_table_holdout(c[0]) for c in table], device=device)
    right = torch.tensor([read_answer(s) == Fraction(c[4]) for s, c in zip(answers, table)], device=device, dtype=torch.float64)
    rng = np.random.default_rng(0)
    report = {"sha256": digest, "state_dim": x.shape[1], "ops": {}, "host": host}
    with host_stage(host, "ridge"):
        for o in "+-*":
            m = torch.as_tensor(ops == o, device=device)
            fit = ~held[m]
            row = {"cells_fit": int(fit.sum()), "cells_holdout": int((~fit).sum()), "emitted_holdout": float(right[m][~fit].mean()), "emitted_fit": float(right[m][fit].mean())}
            null = result[m].clone()
            null[fit] = null[fit][torch.as_tensor(rng.permutation(int(fit.sum())), device=device)]
            names = ("a", "b", "result", "result_null")
            row.update(zip(names, ridge_reads(x[m], torch.stack([a[m], b[m], result[m], null], 1), fit, rng)))
            report["ops"][o] = row
    print(label, json.dumps(report), flush=True)
    del actor, std, decoder
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    from .env import TextEnv, load_pretrained

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path, or label=parent for the pretrained weights")
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    host = {"budget": host_budget()}
    with host_stage(host, "load_pretrained"):
        pre = load_pretrained(args.pretrain, device, arm="latent")
    print("host", json.dumps(host), flush=True)
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    summary = {"schema": "latent_primitive_readout/v2", "host": host, "checkpoints": {s.split("=", 1)[0]: probe(pre, env, device, args, s) for s in args.checkpoint}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
