"""What carries a full-history think run's interference into its answers, at fixed weights (CUDA; queue
it through mlq). Thoughts always generate under their whole causal history; interventions act only on
what later queries (the closers ``</think> <answer>``, then each answer step) do with the thought keys,
so the thought stream is the control's. ``think_attribution_probe`` showed that hiding those keys
recovers accuracy; that does not say why, since hiding moves routing and content together.

- where: hide from the closers only, or from the answer steps only;
- layer and head: hide at one layer, or at all but one, or at one head of one layer;
- content vs routing: keep attention as it is and replace the thoughts' cached values or keys, per layer
  group: zeroed (the mass is lost, not redistributed), another row's (``roll``), or the batch mean;
- depth: only slot s visible, count fixed at 1;
- representation: closed-loop thoughts snapped to their nearest token prototype, so the stream stays
  on the token manifold the predictor trained on.

Attention weights are correlates. These cells change an input to the answer and read the answer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import load_pretrained
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_necessity import nearest_tokens, policy_at

SCHEMA = "latent_think_causal/v1"
LAYERS, HEADS = 4, 4
DEPTHS = (0, 1, 3, 7, 15, 31, 63, 99)


def cells() -> dict[str, dict]:
    out = {"control": {}, "hide_all": {"hide": "all"}, "hide_closers": {"hide": "closers"},
           "hide_answers": {"hide": "answers"},
           "v_zero": {"v": "zero"}, "v_roll": {"v": "roll"}, "v_mean": {"v": "mean"},
           "k_roll": {"k": "roll"}, "kv_roll": {"k": "roll", "v": "roll"}, "snap": {"snap": True}}
    for i in range(LAYERS):
        out[f"hide_L{i}"] = {"hide": "all", "layers": (i,)}
        out[f"only_L{i}"] = {"hide": "all", "layers": tuple(j for j in range(LAYERS) if j != i)}
        out[f"v_zero_L{i}"] = {"v": "zero", "layers": (i,)}
        for h in range(HEADS):
            out[f"hide_L{i}_h{h}"] = {"hide": "all", "layers": (i,), "heads": (h,)}
    for s in DEPTHS:
        out[f"only_slot{s}"] = {"hide": "all", "visible": (s,)}
    return out


class Intervene:
    """Pre-hooks on the predictor's blocks, for queries after the thoughts of a dict-cache rollout."""

    def __init__(self, actor, cols: slice, cell: dict):
        self.cols, self.cell = cols, cell
        self.layers = cell.get("layers", tuple(range(len(actor.predictor.blocks))))
        self.handles = [b.register_forward_pre_hook(self.hook(i)) for i, b in enumerate(actor.predictor.blocks)]

    def close(self):
        for h in self.handles:
            h.remove()

    def replace(self, x: torch.Tensor, how: str) -> torch.Tensor:
        part = x[:, :, self.cols]
        if how == "zero":
            return torch.zeros_like(part)
        if how == "roll":
            return part.roll(1, 0)
        if how == "mean":
            return part.mean(0, keepdim=True).expand_as(part)
        raise ValueError(how)

    def hook(self, layer: int):
        def run(block, args):
            x, cache, causal, mask = args
            if layer not in self.layers or "k" not in cache or cache["k"].shape[2] < self.cols.stop:
                return None
            closers = x.shape[1] == 2
            if closers:  # the thoughts' keys are final here; the edit persists in the cache for the answer steps
                for name, field in (("k", "k"), ("v", "v")):
                    if name in self.cell:
                        cache[field] = cache[field].clone()
                        cache[field][:, :, self.cols] = self.replace(cache[field], self.cell[name])
            hide = self.cell.get("hide")
            if hide is None or (hide == "closers" and not closers) or (hide == "answers" and closers):
                return None
            b, t = x.shape[:2]
            m = mask.expand(b, block.heads, t, mask.shape[-1]).clone()
            heads = list(self.cell.get("heads", range(block.heads)))
            hidden = torch.ones(self.cols.stop - self.cols.start, dtype=torch.bool, device=x.device)
            hidden[list(self.cell.get("visible", ()))] = False
            m[:, heads, :, self.cols.start:self.cols.stop] &= ~hidden
            return x, cache, causal, m
        return run


def rollout(actor, decoder, episodes, slots: int, positions: int, max_answer: int, cell: dict, chunk: int = 1024):
    rewards = []
    for start in range(0, len(episodes), chunk):
        part = episodes.select(np.arange(start, min(start + chunk, len(episodes))))
        width = max(len(part.prompt(i, slots)) for i in range(len(part)))
        hooks = Intervene(actor, think_columns(width, slots), cell)
        noise_map = None
        if cell.get("snap"):
            def noise_map(kind, mu, scale, eps):
                return decoder.prototypes[decoder(mu).argmax(-1)].to(mu.dtype) if kind == "thought" else mu
        try:
            ro = episode_rollout(actor, decoder, part, slots=slots, max_answer=max_answer, think=True,
                                 think_positions=positions, noise_map=noise_map)
        finally:
            hooks.close()
        rewards.append(ro.rewards.float().cpu())
    return torch.cat(rewards).numpy()


def thought_geometry(actor, decoder, episodes, slots, positions, max_answer, rows: int = 512) -> dict:
    """Per-slot deterministic thoughts against the prompt's encoder latents: norm and distance to the
    nearest prototype (off-manifold-ness), and the same for the prompt, whose latents the predictor trained on."""
    part = episodes.select(np.arange(rows))
    ro = episode_rollout(actor, decoder, part, slots=slots, max_answer=max_answer, think=True, think_positions=positions)
    cols = think_columns(ro.prompt_latents.shape[1], slots)
    z = ro.prompt_latents[:, cols].float()
    proto = decoder.prototypes.to(z.dtype)

    def stat(x):
        tok = nearest_tokens(decoder, x)
        return {"norm": float(x.norm(dim=-1).mean()), "to_prototype": float((x - proto[tok]).norm(dim=-1).mean())}

    prompt = ro.prompt_latents[:, :cols.start].float()[ro.prompt_valid[:, :cols.start]]
    return {"prompt": stat(prompt[None])} | {f"slot{s}": stat(z[:, s:s + 1]) for s in DEPTHS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0)
    modules = np.array(episodes.modules)
    summary = {"schema": SCHEMA, "prompts": len(episodes), "think": args.think_slots, "positions": args.positions, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        actor, _, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        rng = np.random.default_rng(0)
        report = {"path": path, "sha256": digest, "iteration": iteration, "cells": {}}
        with torch.inference_mode():
            report["geometry"] = thought_geometry(actor, decoder, episodes, corpus.slots + args.think_slots, args.positions, pre.env.max_answer)
            control = None
            for name, cell in cells().items():
                r = rollout(actor, decoder, episodes, corpus.slots + args.think_slots, args.positions, pre.env.max_answer, cell)
                control = r if control is None else control
                report["cells"][name] = {"det": float(r.mean()), "minus_control": paired(r, control, rng),
                                         "place_value": float(r[modules == "numbers__place_value"].mean())}
                print(label, name, round(float(r.mean()), 4), flush=True)
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
