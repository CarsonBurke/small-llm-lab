"""Fixed-workspace layouts at fixed weights, deterministic, on the dev panel think-8 and think-100 share
(CUDA; queue it through mlq). Each cell is K thoughts in a window of W (``text.episode_rollout``'s
``think_window``), scored beside the embedded answer the thoughts spell. Gate for training a workspace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import load_pretrained
from .text import episode_rollout, grade, think_columns
from .think_attribution_probe import embedded_answers
from .think_necessity import nearest_tokens, policy_at

SCHEMA = "latent_think_window_gate/v1"
CELLS = ((8, 8), (8, 4), (8, 2), (16, 8), (32, 8), (100, 8), (32, 2), (100, 2), (100, 1), (32, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + 8).panel(256, 0)
    summary = {"schema": SCHEMA, "prompts": len(episodes), "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        actor, _, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        cells = {}
        with torch.inference_mode():
            for k, w in CELLS:
                rewards, spelled = [], []
                for start in range(0, len(episodes), 1024):
                    part = episodes.select(np.arange(start, min(start + 1024, len(episodes))))
                    ro = episode_rollout(actor, decoder, part, slots=corpus.slots + k, max_answer=pre.env.max_answer,
                                         think=True, think_positions=w, think_window=w)
                    rewards.append(ro.rewards.float().cpu())
                    z = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], k)].float()
                    spelled += embedded_answers(episodes.vocab, nearest_tokens(decoder, z).cpu().tolist())
                r = torch.cat(rewards).numpy()
                cells[f"k{k}_w{w}"] = {"det": float(r.mean()),
                                       "embedded_right": float(grade(spelled, episodes.answers).float().mean())}
                print(label, f"k{k}_w{w}", cells[f"k{k}_w{w}"], flush=True)
        summary["checkpoints"][label] = {"path": path, "sha256": digest, "iteration": iteration, "cells": cells}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
