"""Which trained component carries a latent RL run's gain? (CUDA; queue it through mlq.)

The dev panel under every pairing of {parent, trained} actor (predictor, encoder, std head) with
{parent, trained} decoder prototypes, at fixed weights and with common noise: each cell's rollouts draw
the same Gaussian stream. Per cell, over the panel's prompts: E q under the policy's noise, q at the
mean latents (no noise), the within-prompt spread of q and the decoder's entropy, each with
a paired SE against the parent cell. The gain's interaction is the fourth difference; the components
coadapted in training, so a swapped cell measures a component in the other's context, not its
contribution in isolation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv
from .marginal import expected_exact_match
from .sigma_probe import load

SEED = 9 << 60


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, nargs="+", help="latent RL checkpoints")
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    return ap.parse_args(argv)


def panel(episodes, per_module: int) -> list[int]:
    """Each module's first ``per_module`` prompts, in the split's order."""
    seen, keep = {}, []
    for i, module in enumerate(episodes.modules):
        seen[module] = seen.get(module, 0) + 1
        if seen[module] <= per_module:
            keep.append(i)
    return keep


@torch.no_grad()
def cell(env, actor, std, decoder, episodes, index, args, device) -> dict:
    sampled, mean, spread, entropy = [], [], [], []
    for start in range(0, len(index), args.prompts):
        prompts = episodes.select(index[start:start + args.prompts])
        lattice = env.answer_lattice(prompts, args.group, device)
        gen = torch.Generator(device=device).manual_seed(SEED + start)
        ro = env.rollout(actor, decoder, prompts, std=std, generator=gen, group=args.group, horizon=lattice.horizon)
        logp = decoder(ro.latents).float().log_softmax(-1)
        q = expected_exact_match(logp, ro.valid, lattice).double().view(-1, args.group)
        sampled.append(q.mean(1))
        spread.append(q.std(1, unbiased=False))
        ent = -(logp.exp() * logp).sum(-1)
        entropy.append((ent * ro.valid).sum(1).view(-1, args.group).mean(1) / ro.valid.sum(1).view(-1, args.group).float().mean(1))
        lattice = env.answer_lattice(prompts, 1, device)
        det = env.rollout(actor, decoder, prompts, group=1, horizon=lattice.horizon)
        mean.append(expected_exact_match(decoder(det.latents).float().log_softmax(-1), det.valid, lattice).double())
    return {name: torch.cat(v).cpu().numpy() for name, v in (("sampled_q", sampled), ("mean_q", mean),
                                                              ("spread", spread), ("entropy", entropy))}


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ns = argparse.Namespace(**{**vars(args), "checkpoint": "parent"})
    pre, p_actor, p_std, p_decoder, slots, _, _ = load(ns, device)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots, static_kv=True)
    episodes = env.corpus.splits["dev"]
    index = panel(episodes, args.per_module)
    results = []
    for checkpoint in args.checkpoint:
        ns = argparse.Namespace(**{**vars(args), "checkpoint": checkpoint})
        _, actor, std, decoder, _, digest, iteration = load(ns, device)
        cells = {}
        for a_name, (a, s) in (("parent", (p_actor, p_std)), ("trained", (actor, std))):
            for d_name, d in (("parent", p_decoder), ("trained", decoder)):
                cells[f"actor_{a_name}__decoder_{d_name}"] = cell(env, a, s, d, episodes, index, args, device)
        base = cells["actor_parent__decoder_parent"]
        out = {}
        for name, c in cells.items():
            out[name] = {}
            for metric, v in c.items():
                diff = v - base[metric]
                out[name][metric] = {"mean": float(v.mean()), "diff_parent": float(diff.mean()),
                                     "diff_se": float(diff.std() / np.sqrt(len(diff)))}
        results.append({"checkpoint": checkpoint, "sha256": digest, "iteration": iteration, "prompts": len(index),
                        "cells": out})
        print(json.dumps({"iteration": iteration, **{n: {m: round(e["mean"], 4) for m, e in c.items()}
                                                     for n, c in out.items()}}), flush=True)
    (args.out / "component_swap.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                              "results": results}, indent=2))


if __name__ == "__main__":
    main()
