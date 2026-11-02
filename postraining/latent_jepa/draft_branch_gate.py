"""Can state-dependent branching give frozen drafts different answers (CUDA; queue through mlq)?

Margin branching: block 0 runs as is, recording each answer token's margin over its runner-up. Block b crosses the decision
boundary at block 0's b-th smallest margin, the minimal move of the mean that makes the runner-up win, using no extra
backbone pass. Compared on the same weights with drafts at their means and at the std head's isotropic noise. Any-correct
bounds what a perfect selector could gain; nothing here selects, so it does not show that emit can."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .drafts import DraftLayout, draft_answers
from .env import TextEnv, load_pretrained
from .model import PrototypeDecoder
from .think_necessity import policy_at

SCHEMA = "latent_draft_branch_gate/v1"
MARGIN = .1


def linear_readout(decoder) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(rows, vocab) W and the offset of logits = z W^T + b."""
    if isinstance(decoder, PrototypeDecoder):
        return decoder.prototypes.float(), None
    return decoder.net.weight.float(), decoder.net.bias.float()


def crossing(z: torch.Tensor, weights: torch.Tensor, logits: torch.Tensor, to: torch.Tensor, margin: float = MARGIN) -> torch.Tensor:
    """(rows, k) the smallest move of ``z`` along c_to - c_top that makes token ``to`` beat the current top by ``margin``."""
    top = logits.argmax(-1)
    rows = torch.arange(len(z), device=z.device)
    step = weights[to] - weights[top]
    gap = logits[rows, top] - logits[rows, to] + margin
    return z + (gap / step.square().sum(-1).clamp_min(1e-12))[:, None] * step


def margin_branch(decoder, layout: DraftLayout, end_token: int):
    """A rollout ``noise_map`` for thoughts; answers stay at their means."""
    weights, _ = linear_readout(decoder)
    state = {"s": 0, "margins": None}

    def feed(kind, mu, scale, eps):
        if kind != "thought":
            return mu
        s, state["s"] = state["s"], state["s"] + 1
        block, j = s // layout.period, s % layout.period - 2
        if j < 0:
            return mu
        logits = decoder(mu).float()
        best = logits.topk(2, -1)
        rows = len(mu)
        if block == 0:
            if state["margins"] is None:
                state["margins"], state["ended"] = torch.full((rows, layout.width), torch.inf, device=mu.device), torch.zeros(rows, dtype=torch.bool, device=mu.device)
            state["margins"][:, j] = torch.where(state["ended"], torch.inf, best.values[:, 0] - best.values[:, 1])
            state["ended"] = state["ended"] | (best.indices[:, 0] == end_token)
            return mu
        if j == 0:
            state["at"] = state["margins"].argsort(1)[:, block - 1]
            state["usable"] = state["margins"].sort(1).values[:, block - 1].isfinite()
        flip = (state["at"] == j) & state["usable"]
        return torch.where(flip[:, None], crossing(mu, weights, logits, best.indices[:, 1]).to(mu.dtype), mu)
    return feed


def read(ro, decoder, episodes, layout) -> dict:
    drafts = draft_answers(ro, decoder, episodes.vocab, layout)
    gold = episodes.answers
    right = np.array([[d == g for d in row] for row, g in zip(drafts, gold)], float)
    emit = ro.rewards.float().cpu().numpy()
    return {"right": right, "emit": emit, "any": right.max(1), "identical": np.array([len(set(r)) == 1 for r in drafts], float),
            "distinct": np.array([len(set(r)) for r in drafts], float)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        contract = torch.load(path, map_location="cpu", weights_only=False)["contract"]["think"]
        layout = DraftLayout(contract["drafts"]["blocks"], contract["drafts"]["width"])
        actor, std, decoder, slots, _, iteration, digest = policy_at(pre, label, path, args, device, refuse_drafts=False)
        common = dict(think=slots, think_positions=contract.get("positions", 0), own_thought_rows=True, draft_period=layout.period)
        free, noisy = TextEnv(corpus, pre.env.max_answer, thought_noise=False, **common), TextEnv(corpus, pre.env.max_answer, **common)
        report = {"sha256": digest, "iteration": iteration}
        for split in ("dev", "sealed"):
            episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots + free.think_positions).panel(args.per_module, 0)
            parts = {"means": [], "isotropic": [], "branch": []}
            with torch.inference_mode():
                for at in range(0, len(episodes), args.chunk):
                    part = episodes.select(np.arange(at, min(at + args.chunk, len(episodes))))
                    parts["means"].append(read(free.rollout(actor, decoder, part), decoder, part, layout))
                    parts["isotropic"].append(read(noisy.rollout(actor, decoder, part, std=std, answer_noise=False, generator=torch.Generator(device=device).manual_seed(at)), decoder, part, layout))
                    parts["branch"].append(read(free.rollout(actor, decoder, part, noise_map=margin_branch(decoder, layout, episodes.vocab.end_answer)), decoder, part, layout))
            out = {}
            for name, chunks in parts.items():
                joined = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
                out[name] = {"emit": joined["emit"].mean(), "any_correct": joined["any"].mean(), "identical": joined["identical"].mean(),
                             "distinct": joined["distinct"].mean(), "by_block": joined["right"].mean(0).round(4).tolist()}
            report[split] = out
            print(label, split, json.dumps(out, default=float), flush=True)
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
