"""What a K = 0 policy gets by simply being asked each final reduction (CUDA; queue through mlq): the floor a reader of that
block has to beat. Dev panel only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .chain_ceiling import ask, read_answer
from .drafts import last_step, step_leaks
from .env import TextEnv, load_pretrained
from .think_necessity import policy_at


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, required=True, help="a dev outcomes file of the checkpoint, for its panel and direct rewards")
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    args.think_slots = 0
    actor, _, decoder, *_, digest = policy_at(pre, "ask", str(args.checkpoint), args, device)
    rows = [r for r in map(json.loads, open(args.outcomes)) if last_step(r["module"], r["question"], r["target"]) is not None]
    steps = [last_step(r["module"], r["question"], r["target"]) for r in rows]
    answers = ask(env, actor, decoder, steps)
    right = np.array([read_answer(a) == read_answer(r["target"]) for a, r in zip(answers, rows)])
    clean = np.array([not step_leaks(s, r["target"]) for s, r in zip(steps, rows)])
    direct = np.array([r["reward"] for r in rows])
    summary = {"schema": "latent_last_step_ask/v1", "sha256": digest, "n": len(rows), "clean_n": int(clean.sum()), "asked": float(right.mean()), "clean_asked": float(right[clean].mean()), "clean_direct": float(direct[clean].mean())}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
