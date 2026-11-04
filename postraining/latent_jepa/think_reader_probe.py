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

from .critic import sequence
from .env import TextEnv, load_pretrained
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_causal_probe import Intervene
from .think_interface_probe import donors
from .gated_reader import add_gates
from .think_necessity import policy_at

SCHEMA = "latent_think_reader/v2"
PERTURB = (0.03, 0.1)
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


def perturbed_thoughts(gain: float):
    """Each thought off its mean by ``gain`` times fresh unit noise (a fragility read), the answer at its mean."""
    def feed(kind, mu, scale, eps):
        return mu + gain * eps if kind == "thought" else mu
    return feed


def stream_stats(actor, ro) -> dict:
    """Is a deterministic thought stream moving? Per checkpoint, over rows of ``ro``: step distance against the
    stream's spread, how many of its thoughts are distinct, how much differs between prompts, and each layer's
    key and value norms by depth."""
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    z = ro.prompt_latents[:, cols].double()
    steps = (z[:, 1:] - z[:, :-1]).norm(dim=-1)
    spread = (z - z.mean(1, keepdim=True)).norm(dim=-1).mean(1)
    across = (z - z.mean(0, keepdim=True)).norm(dim=-1)
    distinct = [len(torch.unique(row.round(decimals=2), dim=0)) for row in z[:64].float()]
    k = ro.think // 5
    z_all, key_valid, _ = sequence(ro.prompt_latents, ro.prompt_valid, ro.latents, ro.valid)
    positions, mask = ro.layout(key_valid[:, :-1], actor.cfg.max_len)
    caches = actor.new_caches()
    actor.predict(z_all[:, :-1], caches=caches, positions=positions, mask=mask, track=False)
    return {"step_distance_by_fifth": [float(steps[:, i:i + k].mean()) for i in range(0, ro.think - 1, k)],
            "spread_within_row": float(spread.mean()),
            "across_prompts_by_fifth": [float(across[:, i:i + k].mean()) for i in range(0, ro.think, k)],
            "distinct_of_slots": float(np.mean(distinct)),
            "layers": [{name: [float(c[name][:, :, cols.start + i:cols.start + i + k].norm(dim=-1).mean()) for i in range(0, ro.think, k)]
                        for name in ("k", "v")} for c in caches]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--own-thought-rows", action="store_true")
    ap.add_argument("--gated-thoughts", action="store_true")
    ap.add_argument("--thought-row-init", choices=("spread", "near"), default="spread")
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--split", action="append", default=None, choices=("dev", "sealed"))
    args = ap.parse_args(argv)
    args.split = args.split or ["dev"]
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus, max_answer = pre.env.corpus, pre.env.max_answer
    env = TextEnv(corpus, max_answer, think=args.think_slots, think_positions=args.positions, own_thought_rows=args.own_thought_rows)
    panels = {split: corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0) for split in args.split}
    summary = {"schema": SCHEMA, "prompts": {k: len(v) for k, v in panels.items()}, "think": args.think_slots, "positions": args.positions, "checkpoints": {}}
    for label, path, split in ((*c.split("=", 1), split) for c in args.checkpoint for split in args.split):
        episodes = panels[split]
        foreign = donors(np.array(episodes.modules))
        actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        if args.own_thought_rows and actor.predictor.pos.shape[0] == actor.cfg.max_len:
            actor.predictor.add_thought_rows(args.think_slots, None if args.thought_row_init == "spread"
                                             else (env.thought_row_start(), 8))  # a checkpoint from before the rows
            if args.gated_thoughts:
                add_gates(actor)
        rng = np.random.default_rng(0)
        out = {name: [] for name in FORCED}
        ce = {name: [] for name in FORCED}
        free = {"self_fed": [], "self_fed_hide_all": [], "prototype_fed": [], "k0": [], "self_fed_foreign": [],
                **{f"perturbed_{gain}": [] for gain in PERTURB}}
        stream = None
        with torch.inference_mode():
            for start in range(0, len(episodes), args.chunk):
                part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
                ro = env.rollout(actor, decoder, part)
                if stream is None:
                    stream = stream_stats(actor, ro)
                donor = env.rollout(actor, decoder, episodes.select(foreign[start:start + len(part)]))
                cols = think_columns(donor.prompt_latents.shape[1], donor.think)
                free["self_fed_foreign"].append(env.rollout(actor, decoder, part, think_forced=donor.prompt_latents[:, cols],
                                                            think_override=torch.ones(donor.think, dtype=torch.bool, device=device)).rewards.float().cpu())
                for gain in PERTURB:
                    free[f"perturbed_{gain}"].append(env.rollout(actor, decoder, part, noise_map=perturbed_thoughts(gain), std=std,
                                                                 generator=torch.Generator(device=device).manual_seed(start)).rewards.float().cpu())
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
        report = {"path": path, "sha256": digest, "iteration": iteration, "split": split, "forced": {}, "free": {}, "stream": stream}
        own = torch.cat(out["own"]).numpy()
        for name in FORCED:
            x = torch.cat(out[name]).numpy()
            report["forced"][name] = {"exact": float(x.mean()), "ce": float(torch.cat(ce[name]).mean()), "minus_own": paired(x, own, rng)}
            print(label, split, "forced", name, round(float(x.mean()), 4), round(report["forced"][name]["ce"], 4), flush=True)
        control = torch.cat(free["self_fed"]).numpy()
        for name, parts in free.items():
            x = torch.cat(parts).numpy()
            report["free"][name] = {"det": float(x.mean()), "minus_self_fed": paired(x, control, rng)}
            print(label, split, name, round(float(x.mean()), 4), flush=True)
        report["forced_minus_self_fed"] = paired(own, control, rng)
        summary["checkpoints"][f"{label}/{split}"] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
