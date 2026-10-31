"""Frozen readout: is the rollout-replay gap rounding or a real mismatch? On training-shaped batches, each
rollout path (static caches, dict caches) against its fp32 replay and an fp64 replay of the same actions.
Rounding leaves all gaps small and similar in kind; a wrong layout or state stays against fp64, on both
replays' side of the rollout, and is of the order of the noise."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .critic import sequence
from .env import TextEnv, load_pretrained
from .rl import latent_policy
from .think_necessity import policy_at

SCHEMA = "latent-jepa-replay-gap-v1"


def replay64(actor64, ro) -> torch.Tensor:
    """(B, K + A, k) means of an fp64 replay of ``ro``'s recorded inputs."""
    z, key_valid, _ = sequence(ro.prompt_latents, ro.prompt_valid, ro.latents, ro.valid)
    positions, mask = ro.layout(key_valid[:, :-1], actor64.cfg.max_len)
    return actor64.predict(z[:, :-1].double(), positions=positions, mask=mask, track=False)[0][:, -ro.actions()[1].shape[1]:]


def gaps(ro, mu32, sigma, mu64) -> dict:
    means = ro.actions()[1]
    k = ro.think
    scaled = lambda d: (d[:, k:].abs() / sigma[:, k:]).amax(-1)[ro.valid]
    a, b, c = scaled(mu32 - means), scaled(mu32.double() - mu64), scaled(means.double() - mu64)
    stat = lambda x: {"mean": float(x.mean()), "p99": float(x.float().quantile(.99)), "max": float(x.max())}
    return {"rollout_vs_replay32": stat(a), "replay32_vs_replay64": stat(b), "rollout_vs_replay64": stat(c)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--batches", type=int, default=8)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    summary = {"schema": SCHEMA, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        think = torch.load(path, map_location="cpu", weights_only=False)["contract"]["think"]
        actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        actor64 = copy.deepcopy(actor).double()
        env = TextEnv(pre.env.corpus, pre.env.max_answer, think=think["slots"], think_positions=think["positions"],
                      thought_noise=False, own_thought_rows=think.get("thought_rows") == "own")
        cell = {"iter": iteration, "sha256": digest, "think": think}
        for name, static in (("static", True), ("dict", False)):
            env.static_kv = static
            rows = []
            for b in range(args.batches):
                prompts = env.train.select(np.random.default_rng(b).choice(len(env.train), 64, replace=False))
                with torch.no_grad():
                    ro = env.rollout(actor, decoder, prompts, std=std, group=16,
                                     generator=torch.Generator(device=device).manual_seed(b))
                    mu, sigma = latent_policy(actor, std, ro)
                    rows.append(gaps(ro, mu, sigma, replay64(actor64, ro)))
            cell[name] = rows
        summary["checkpoints"][label] = cell
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
