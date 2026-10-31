"""Frozen readout: how the first answer query's attention falls over the thought slots, per predictor
block. A reader that addresses thoughts spends mass on few slots, and on different slots for different
prompts; own versus foreign answers alone cannot show that."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv
from .env import TextEnv, load_pretrained
from .text import think_columns
from .think_necessity import policy_at

SCHEMA = "latent-jepa-think-attention-v1"


def slot_attention(actor, ro) -> torch.Tensor:
    """(blocks, rows, heads, K): the last prompt column's attention mass per thought slot, on the replayed
    prompt; that column's output predicts the first answer latent."""
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    positions, mask = ro.layout(ro.prompt_valid, actor.cfg.max_len)
    masses, handles = [], []

    def read(block, args):
        x, _, _, m = args
        b, t, d = x.shape
        q, k, _ = block.qkv(block.norm1(x)).view(b, t, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
        att = (q[:, :, -1:].float() @ k.float().transpose(-1, -2)) * (d // block.heads) ** -0.5
        att = att.masked_fill(~m[:, :, -1:], -torch.inf).softmax(-1)
        masses.append(att[:, :, 0, cols.start:cols.stop].cpu())

    handles = [block.register_forward_pre_hook(read) for block in actor.predictor.blocks]
    try:
        actor.predict(ro.prompt_latents.to(next(actor.parameters()).dtype), positions=positions, mask=mask, track=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(masses)


def summarize(mass: torch.Tensor) -> list[dict]:
    """Per block, over rows and heads: mass on all thoughts; the effective slot count of a row's own
    distribution and of the panel's; how far a row's distribution sits from the panel's (total variation),
    which is zero if the slots are read the same way for every prompt."""
    out = []
    for block in mass:
        total = block.sum(-1)
        shape = block / total[..., None].clamp_min(1e-12)
        panel = shape.mean(0, keepdim=True)
        entropy = -(shape * shape.clamp_min(1e-12).log()).sum(-1)
        panel_entropy = -(panel * panel.clamp_min(1e-12).log()).sum(-1)
        out.append({"thought_mass": float(total.mean()), "row_effective_slots": float(entropy.exp().mean()),
                    "panel_effective_slots": float(panel_entropy.exp().mean()),
                    "row_panel_tv": float(.5 * (shape - panel).abs().sum(-1).mean()),
                    "profile": block.mean((0, 1)).tolist()})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus, max_answer = pre.env.corpus, pre.env.max_answer
    summary = {"schema": SCHEMA, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        think = torch.load(path, map_location="cpu", weights_only=False)["contract"]["think"]
        actor, _, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        own = think.get("thought_rows") == "own"
        env = TextEnv(corpus, max_answer, think=think["slots"], think_positions=think["positions"], own_thought_rows=own)
        cell = {"iter": iteration, "sha256": digest, "think": think}
        for split in ("dev", "sealed"):
            episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots + think["positions"]).panel(256, 0)
            parts = []
            with torch.inference_mode():
                for start in range(0, len(episodes), args.chunk):
                    part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
                    parts.append(slot_attention(actor, env.rollout(actor, decoder, part)))
            cell[split] = summarize(torch.cat(parts, 1))
        summary["checkpoints"][label] = cell
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
