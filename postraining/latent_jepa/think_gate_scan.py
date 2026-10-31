"""Is anything in a frozen writer's thoughts worth reading? At a gated reader's fixed weights (CUDA; queue it
through mlq), every gate is set to a constant, overall or at one layer, and answers are read with the row's own
thoughts and with a same-module donor's. A training run's gates can stay closed because reading harms or because
the estimator finds no direction; this asks the first without the estimator. Queries, keys and values are the
reader's, unadapted to reading, so a flat curve does not show the thoughts hold nothing."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .env import load_pretrained
from .gated_reader import GatedEnv, add_gates, frozen_writer
from .marginal import load_grader
from .think_attribution_probe import paired
from .think_interface_probe import donors

SCHEMA = "latent_think_gate_scan/v1"
GAINS = (-0.5, -0.1, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


class ForeignEnv(GatedEnv):
    """The writer's thoughts of a same-module donor, each row reading another prompt's stream."""

    def rollout(self, model, decoder, prompts, **kwargs):
        donor = prompts.select(donors(np.array(prompts.modules)))
        inner = self.rollout_thoughts(donor, **{k: kwargs[k] for k in ("std", "generator", "group") if k in kwargs})
        return super(GatedEnv, self).rollout(model, decoder, prompts, think_forced=inner,
                                             think_override=torch.ones(self.think, dtype=torch.bool, device=inner.device), **kwargs)


def set_gates(actor, gain: float, layers: tuple[int, ...]) -> None:
    for i, block in enumerate(actor.predictor.blocks):
        block.gate_w.zero_()
        block.gate_b.fill_(gain if i in layers else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--writer", type=Path, required=True)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus, max_answer = pre.env.corpus, pre.env.max_answer
    decoder, _ = load_grader(None, pre.model, device)
    std = P.ThoughtStd(pre.model.cfg.dim, pre.model.cfg.latent_dim, args.initial_std).to(device)
    writer = frozen_writer(args.writer, pre.model, decoder, std, device)
    actor = copy.deepcopy(pre.model).eval().requires_grad_(False)
    add_gates(actor)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    actor.load_state_dict(state["actor"])
    actor.requires_grad_(False)
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    own, foreign = GatedEnv(corpus, max_answer, args.think_slots, writer), ForeignEnv(corpus, max_answer, args.think_slots, writer)
    panels = {"dev": corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0),
              "sealed": corpus.splits["sealed"].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0)}
    rng = np.random.default_rng(0)
    trained = {i: (b.gate_w.clone(), b.gate_b.clone()) for i, b in enumerate(actor.predictor.blocks)}
    summary = {"schema": SCHEMA, "iteration": state["iter"], "cells": {}}

    def read(env, episodes):
        return env.rollout(actor, decoder, episodes).rewards.float().cpu().numpy()

    layers_all = tuple(range(len(actor.predictor.blocks)))
    cells = {f"all_{g}": (g, layers_all) for g in GAINS} | {f"L{i}_{g}": (g, (i,)) for i in layers_all for g in (0.1, 0.5)}
    with torch.inference_mode():
        for panel, episodes in panels.items():
            modules = np.array(episodes.modules)
            for i, b in enumerate(actor.predictor.blocks):
                b.gate_w.copy_(trained[i][0])
                b.gate_b.copy_(trained[i][1])
            learned = read(own, episodes)
            set_gates(actor, 0.0, layers_all)
            zero = read(own, episodes)
            summary["cells"][panel] = {"prompts": len(episodes), "learned": float(learned.mean()), "zero": float(zero.mean()),
                                       "learned_minus_zero": paired(learned, zero, rng), "gains": {}}
            np.savez_compressed(args.out / f"{panel}_base.npz", learned=learned, zero=zero, modules=modules)
            for name, (gain, layers) in cells.items():
                set_gates(actor, gain, layers)
                a, b = read(own, episodes), read(foreign, episodes)
                summary["cells"][panel]["gains"][name] = {
                    "own": float(a.mean()), "foreign": float(b.mean()), "own_minus_zero": paired(a, zero, rng),
                    "own_minus_foreign": paired(a, b, rng),
                    "modules": {m: [float(a[modules == m].mean()), float(zero[modules == m].mean())] for m in sorted(set(modules))}}
                print(panel, name, round(float(a.mean()), 4), round(float(b.mean()), 4), flush=True)
                (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
