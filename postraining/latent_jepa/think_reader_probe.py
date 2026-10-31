"""Three separate readings of a think run at fixed weights (CUDA; queue it through mlq), on one stream of
closed-loop thoughts per prompt:

- teacher-forced competence: the gold answer after the row's thoughts, CE and exact match, with the thoughts
  visible, hidden from the queries after them (all, one layer, head L0_h2), or another row's;
- self-fed inference: the free run, as the benches read it, thoughts visible or hidden;
- self-fed inference at K=0, the same weights with no thoughts at all;
- prototype-fed inference: answers fed back as their decoded token's prototype (the encoder path is not
  available under free thoughts), so the gap to self-fed is the reader's dependence on the raw fed-back z.

Teacher forcing cannot show what a run does with its own answer latents, and a free run cannot show what the
reader knows. Hiding acts on masks only, so the thought stream is the control's."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import TextEnv, load_pretrained
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_causal_probe import Intervene
from .think_necessity import policy_at

SCHEMA = "latent_think_reader/v1"
FORCED = {"own": {}, "foreign": {"roll": True}, "hide_all": {"hide": True}, "hide_L0": {"hide": True, "layers": (0,)},
          "hide_L1": {"hide": True, "layers": (1,)}, "hide_L0_h2": {"hide": True, "layers": (0,), "heads": (2,)}}


def forced_answers(actor, decoder, ro, gold, cell: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row (mean CE, exact match) of the gold answer read after ``ro``'s recorded thoughts."""
    tokens, key_valid, targets = gold
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    thoughts = ro.prompt_latents[:, cols]
    if cell.get("roll"):
        thoughts = thoughts.roll(1, 0)

    def splice(x, fill):
        return torch.cat([x[:, :cols.start], fill, x[:, cols.start:]], 1)

    taken = key_valid.new_ones(key_valid.shape[0], ro.think)
    e = splice(actor.encode(tokens), thoughts.to(actor.encode(tokens[:, :1]).dtype))
    key_valid = splice(key_valid, taken)
    tokens = splice(tokens, tokens.new_zeros(tokens.shape[0], ro.think))
    targets = splice(targets, torch.zeros_like(taken))
    positions, mask = ro.layout(key_valid[:, :-1], actor.cfg.max_len)
    handles = []
    if cell.get("hide"):
        layers = cell.get("layers", tuple(range(len(actor.predictor.blocks))))

        def hook(block, args):
            x, cache, causal, m = args
            b, t = x.shape[:2]
            m = m.expand(b, block.heads, t, m.shape[-1]).clone()
            m[:, list(cell.get("heads", range(block.heads))), cols.stop:, cols.start:cols.stop] = False
            return x, cache, causal, m

        handles = [actor.predictor.blocks[i].register_forward_pre_hook(hook) for i in layers]
    try:
        mu = actor.predict(e[:, :-1], positions=positions, mask=mask, track=False)[0].float()
    finally:
        for h in handles:
            h.remove()
    logits = decoder(mu).float()
    gold_next = tokens[:, 1:]
    ce = F.cross_entropy(logits.transpose(1, 2), gold_next, reduction="none")
    count = targets.sum(1).clamp(min=1)
    wrong = (logits.argmax(-1) != gold_next) & targets
    return (ce * targets).sum(1) / count, ~wrong.any(1)


def prototype_fed(decoder):
    def feed(kind, mu, scale, eps):
        return mu if kind == "thought" else decoder.prototypes[decoder(mu).argmax(-1)].to(mu.dtype)
    return feed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus, max_answer = pre.env.corpus, pre.env.max_answer
    env = TextEnv(corpus, max_answer, think=args.think_slots, think_positions=args.positions)
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0)
    summary = {"schema": SCHEMA, "prompts": len(episodes), "think": args.think_slots, "positions": args.positions, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        actor, _, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        rng = np.random.default_rng(0)
        out = {name: [] for name in FORCED}
        ce = {name: [] for name in FORCED}
        free = {"self_fed": [], "self_fed_hide_all": [], "prototype_fed": [], "k0": []}
        with torch.inference_mode():
            for start in range(0, len(episodes), args.chunk):
                part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
                ro = env.rollout(actor, decoder, part)
                free["self_fed"].append(ro.rewards.float().cpu())
                width = ro.prompt_latents.shape[1]
                hooks = Intervene(actor, think_columns(width, args.think_slots), {"hide": "all"})
                try:
                    free["self_fed_hide_all"].append(env.rollout(actor, decoder, part).rewards.float().cpu())
                finally:
                    hooks.close()
                free["prototype_fed"].append(env.rollout(actor, decoder, part, noise_map=prototype_fed(decoder)).rewards.float().cpu())
                free["k0"].append(episode_rollout(actor, decoder, part, slots=corpus.slots, max_answer=max_answer).rewards.float().cpu())
                gold = env.gold_after_thoughts(part, 1, device)
                for name, cell in FORCED.items():
                    c, x = forced_answers(actor, decoder, ro, gold, cell)
                    ce[name].append(c.cpu())
                    out[name].append(x.float().cpu())
        report = {"path": path, "sha256": digest, "iteration": iteration, "forced": {}, "free": {}}
        own = torch.cat(out["own"]).numpy()
        for name in FORCED:
            x = torch.cat(out[name]).numpy()
            report["forced"][name] = {"exact": float(x.mean()), "ce": float(torch.cat(ce[name]).mean()), "minus_own": paired(x, own, rng)}
            print(label, "forced", name, round(float(x.mean()), 4), round(report["forced"][name]["ce"], 4), flush=True)
        control = torch.cat(free["self_fed"]).numpy()
        for name, parts in free.items():
            x = torch.cat(parts).numpy()
            report["free"][name] = {"det": float(x.mean()), "minus_self_fed": paired(x, control, rng)}
            print(label, name, round(float(x.mean()), 4), flush=True)
        report["forced_minus_self_fed"] = paired(own, control, rng)
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
