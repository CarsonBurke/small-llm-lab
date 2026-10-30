"""Where a long thinking run's answer accuracy goes, at fixed weights.

Every checkpoint decides one dev panel (the panel fitting 8 positions of thought, as think-8 and
think-100 share) under layouts and thought ablations of ``text.episode_rollout``. A cell is
(K thoughts, P shared positions, hidden thought keys, thought content):

- dose: K in 0, 8, 16, 32, 64, 100 at P = 8, the closers and answer at one position throughout;
- position: P = 0 and 1 at K = 100, P = 0 at K = 8, moving only the positions;
- visibility: the closers and answer attend to no thoughts, or only the first or last 8;
- content: every thought zero, another prompt's, or the panel's mean at that slot;
- drift: count 100 fed open loop, with the K = 8 run's thoughts each repeated (``tile8``), or each slot's
  own thought frozen from slot S on (``frozen{S}``).

Two identities bound the reading: K = 100, P = 0 with every thought hidden is K = 0, and K = 100,
P = 8 with every thought hidden is K = 8, P = 8 with every thought hidden. The second's difference
from K = 0 is the position shift alone.

Beside the cells: each checkpoint's attention mass at the first answer query over the prompt,
thought and closer keys, per predictor layer; per-slot statistics of the deterministic thoughts; and
sampled accuracy with the thought or the answer noise removed on the same draws.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import load_pretrained
from .model import compress_thought_positions, padded_mask
from .rl import BENCH_CHUNK, BENCH_SEED_DOMAIN, DECODE_SEED_DOMAIN
from .text import episode_rollout, grade, parse_answer, think_columns
from .think_necessity import derangement, nearest_tokens, policy_at

SCHEMA = "latent_think_attribution/v1"
CONTROL = "k100_p8"
LAST_SLOTS = (0, 1, 3, 7, 15, 31, 63, 99)


def _hide(slots: int, keep: slice | None, device):
    hide = torch.ones(slots, dtype=torch.bool, device=device)
    if keep is not None:
        hide[keep] = False
    return hide


# name: K, P, hidden thoughts (None = none, else the slots left visible), content
CELLS = {
    "k0": (0, 0, None, "policy"),
    "k8_p8": (8, 8, None, "policy"),
    "k16_p8": (16, 8, None, "policy"),
    "k32_p8": (32, 8, None, "policy"),
    "k64_p8": (64, 8, None, "policy"),
    CONTROL: (100, 8, None, "policy"),
    "k100_p1": (100, 1, None, "policy"),
    "k100_p0": (100, 0, None, "policy"),
    "k8_p0": (8, 0, None, "policy"),
    "k8_p8_hide": (8, 8, slice(0, 0), "policy"),
    "k8_p0_hide": (8, 0, slice(0, 0), "policy"),
    "k100_p8_hide": (100, 8, slice(0, 0), "policy"),
    "k100_p0_hide": (100, 0, slice(0, 0), "policy"),
    "k100_p8_first8": (100, 8, slice(0, 8), "policy"),
    "k100_p8_last8": (100, 8, slice(92, 100), "policy"),
    "k100_p8_zero": (100, 8, None, "zero"),
    "k100_p8_foreign": (100, 8, None, "foreign"),
    "k100_p8_panel_mean": (100, 8, None, "panel_mean"),
    "k100_p8_first16": (100, 8, slice(0, 16), "policy"),
    "k100_p8_first32": (100, 8, slice(0, 32), "policy"),
    "k100_p8_first64": (100, 8, slice(0, 64), "policy"),
    "k100_p8_spread8": (100, 8, list(range(6, 100, 12)), "policy"),
    "k100_p8_tile8": (100, 8, None, "tile8"),
    "k100_p8_frozen7": (100, 8, None, "frozen7"),
    "k100_p8_frozen30": (100, 8, None, "frozen30"),
    "k100_p8_frozen60": (100, 8, None, "frozen60"),
    "k8_p8_zero": (8, 8, None, "zero"),
    "k8_p8_foreign": (8, 8, None, "foreign"),
}
SAMPLED = {"policy": {}, "thought_mean": {"thought_noise": False}, "answer_mean": {"answer_noise": False}}


def embedded_answers(vocab, tokens: list[list[int]]) -> list[str | None]:
    """What a row's thoughts spell as an answer, read at their nearest tokens: the text after its first
    ``<answer>``, through ``</answer>``."""
    return [parse_answer(vocab, row[row.index(vocab.answer) + 1:]) if vocab.answer in row else None for row in tokens]


def forced_thoughts(content: str, idx, n: int, k: int, actor, det_thoughts: dict, device) -> torch.Tensor:
    """A batch's (rows, k, latent) fed thoughts under ``content``; ``det_thoughts`` holds each K's own."""
    if content == "zero":
        return torch.zeros(len(idx), k, actor.cfg.latent_dim, device=device)
    if content == "tile8":
        return det_thoughts[8][idx][:, torch.arange(k, device=device) * 8 // k]
    own = det_thoughts[k]
    if content == "foreign":
        return own[torch.as_tensor(derangement(n, 0), device=device)[idx]]
    if content == "panel_mean":
        return own.mean(0, keepdim=True).expand(len(idx), -1, -1)
    if content.startswith("frozen"):
        return own[idx][:, torch.arange(k, device=device).clamp(max=int(content[len("frozen"):]))]
    raise ValueError(content)


def decide(actor, decoder, episodes, max_answer: int, cell: tuple, base_slots: int, chunk: int = 1024,
           det_thoughts=None):
    """One cell's deterministic rollout over ``episodes``: (rewards, first answer means, thoughts). Batches of ``chunk`` keep
    dict caches affordable; their left padding differs from the bench's single batch only in rounding."""
    k, p, keep, content = cell
    n, device = len(episodes), next(actor.parameters()).device
    rewards, firsts, drawn = [], [], []
    for start in range(0, n, chunk):
        idx = np.arange(start, min(start + chunk, n))
        forced = {}
        if content != "policy":
            base = forced_thoughts(content, idx, n, k, actor, det_thoughts, device)
            forced = {"think_forced": base.contiguous(), "think_override": torch.ones(k, dtype=torch.bool, device=device)}
        ro = episode_rollout(actor, decoder, episodes.select(idx), slots=base_slots + k, max_answer=max_answer,
                             think=k > 0, think_positions=p if k else None,
                             hide_thoughts=None if keep is None else _hide(k, keep, device), **forced)
        rewards.append(ro.rewards.float().cpu())
        firsts.append(ro.means[:, 0].cpu())
        if k:
            drawn.append(ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], k)])
    return (torch.cat(rewards).numpy(), torch.cat(firsts), torch.cat(drawn) if drawn else None)


def attention_mass(actor, decoder, episodes, max_answer: int, k: int, p: int, base_slots: int, rows: int = 512) -> dict:
    """Mean attention of the first answer query, per predictor layer, over prompt / thought / closer
    keys (heads averaged), and the replay gap to the rollout's first answer mean."""
    part = episodes.select(np.arange(min(rows, len(episodes))))
    ro = episode_rollout(actor, decoder, part, slots=base_slots + k, max_answer=max_answer, think=k > 0,
                         think_positions=p if k else None)
    width = ro.prompt_valid.shape[1]
    cols = think_columns(width, k) if k else slice(width - 2, width - 2)
    positions = (ro.prompt_valid.long().cumsum(1) - 1).clamp(min=0)
    if k:
        positions = compress_thought_positions(positions, cols, p)
    positions, mask = positions.clamp(max=actor.cfg.max_len - 1), padded_mask(ro.prompt_valid)
    captured = {}

    def hook(i):
        def run(block, args):
            x = args[0]
            b, t, d = x.shape
            q, key, _ = block.qkv(block.norm1(x)).view(b, t, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
            score = (q[:, :, -1:] @ key.transpose(-1, -2)) * (d // block.heads) ** -0.5
            captured[i] = score.masked_fill(~mask[:, :, -1:, :], -torch.inf).softmax(-1).mean(1)[:, 0]
        return run

    handles = [b.register_forward_pre_hook(hook(i)) for i, b in enumerate(actor.predictor.blocks)]
    mu, _ = actor.predict(ro.prompt_latents, positions=positions, mask=mask)
    for h in handles:
        h.remove()
    layers = {}
    for i, att in captured.items():
        att = att.double()
        layers[i] = {"prompt": float(att[:, :cols.start].sum(1).mean()), "thought": float(att[:, cols].sum(1).mean()),
                     "closers": float(att[:, cols.stop:].sum(1).mean()),
                     "entropy": float(-(att * att.clamp_min(1e-30).log()).sum(1).mean())}
    return {"layers": layers, "replay_gap": float((mu[:, -1].float() - ro.means[:, 0]).abs().max())}


def slot_stats(actor, decoder, thoughts: torch.Tensor) -> dict:
    """Per-slot deterministic-thought statistics (rows, K, k): whether they stay prompt-dependent."""
    out = {}
    total = thoughts.reshape(-1, thoughts.shape[-1]).float()
    tokens = nearest_tokens(decoder, thoughts.float())
    for s in LAST_SLOTS:
        if s >= thoughts.shape[1]:
            continue
        z = thoughts[:, s].float()
        between = (z - z.mean(0)).pow(2).sum(-1).mean()
        counts = tokens[:, s].bincount().double()
        p = counts[counts > 0] / counts.sum()
        step = None if s == 0 else float((z - thoughts[:, s - 1].float()).norm(dim=-1).mean())
        out[s] = {"norm": float(z.norm(dim=-1).mean()), "between_prompt_rms": float(between.sqrt()),
                  "step_from_previous": step, "token_entropy": float(-(p * p.log()).sum()),
                  "mean_cos_panel": float(F.cosine_similarity(z, z.mean(0, keepdim=True), dim=-1).mean())}
    return {"slots": out, "global_rms": float(total.pow(2).mean().sqrt())}


def paired(a: np.ndarray, b: np.ndarray, rng, draws: int = 4000) -> list[float]:
    d = a.astype(np.float64) - b.astype(np.float64)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.quantile(means, (0.025, 0.975)))]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path of an RL checkpoint, or label=parent")
    ap.add_argument("--reference", action="append", default=[], help="label=outcomes_dev jsonl the cell of the checkpoint's own layout must reproduce")
    ap.add_argument("--sampled", action="append", default=[], help="labels whose k100_p8 is also sampled, with and without each noise")
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=720.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    args.run_dir.mkdir(parents=True, exist_ok=False)
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + 8).panel(args.per_module, 0)
    modules = np.array(episodes.modules)
    references = dict(r.split("=", 1) for r in args.reference)
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "prompts": len(episodes), "control": CONTROL, "checkpoints": {}}
    start = time.perf_counter()
    bench_seed = BENCH_SEED_DOMAIN + (args.seed << 32)
    outcomes = {}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        actor, std, decoder, trained_slots, decode_sample, iteration, digest = policy_at(pre, label, path, args, device)
        rng = np.random.default_rng(0)
        report = {"path": path, "sha256": digest, "iteration": iteration, "trained_slots": trained_slots, "cells": {},
                  "attention": {}, "thoughts": {}}
        with torch.inference_mode():
            results, thoughts_at = {}, {}
            for name in sorted(CELLS, key=lambda c: CELLS[c][3] != "policy"):
                cell = CELLS[name]
                if time.perf_counter() - start > args.seconds:
                    raise SystemExit(f"over budget at {label}/{name}")
                r, first, drawn = decide(actor, decoder, episodes, pre.env.max_answer, cell, corpus.slots,
                                            det_thoughts=thoughts_at)
                if cell[3] == "policy" and cell[2] is None and cell[1] == (8 if cell[0] else 0) and drawn is not None:
                    thoughts_at[cell[0]] = drawn
                results[name] = (r, first)
                print(f"{label} {name}: det {r.mean():.4f} seconds {time.perf_counter() - start:.0f}", flush=True)
            base_first = results["k0"][1]
            for name, (r, first) in results.items():
                report["cells"][name] = {
                    "det": float(r.mean()), "minus_control": paired(r, results[CONTROL][0], rng),
                    "minus_k0": paired(r, results["k0"][0], rng),
                    "first_mean_rms_from_k0": float((first - base_first).pow(2).mean().sqrt()),
                    "first_token_agrees_k0": float((decoder(first.to(device)).argmax(-1)
                                                    == decoder(base_first.to(device)).argmax(-1)).float().mean()),
                    "modules": {m: float(r[modules == m].mean()) for m in sorted(set(modules.tolist()))}}
            gap = float(np.abs(results["k100_p0_hide"][0] - results["k0"][0]).mean())
            gap8 = float(np.abs(results["k100_p8_hide"][0] - results["k8_p8_hide"][0]).mean())
            report["identities"] = {"k100_p0_hide_vs_k0_outcome_gap": gap, "k100_p8_hide_vs_k8_p8_hide_outcome_gap": gap8}
            print(f"{label} identities {gap:.5f} {gap8:.5f}", flush=True)
            if label in references:
                ref = [json.loads(line) for line in open(references[label])]
                k = {100: CONTROL, 8: "k8_p8", 0: "k0"}[trained_slots]
                if [x["question"] for x in ref] != list(episodes.questions):
                    raise SystemExit(f"{label}: {references[label]} is another panel")
                saved = np.array([x["reward"] for x in ref])
                # The bench's own call: the whole panel in one batch, over static and over dict caches. The
                # cells' 1024-row chunks differ from it only by their padding, which ``chunked_flips`` measures.
                flips = {"chunked_flips": float((results[k][0] != saved).mean()),
                         "chunked_shift": float(results[k][0].mean() - saved.mean())}
                for name, static in (("whole_static_flips", True), ("whole_eager_flips", False)):
                    whole = episode_rollout(actor, decoder, episodes, slots=corpus.slots + trained_slots,
                                            max_answer=pre.env.max_answer, think=trained_slots > 0,
                                            think_positions=CELLS[k][1] if trained_slots else None, static_kv=static)
                    flips[name] = float((whole.rewards.float().cpu().numpy() != saved).mean())
                report["reference"] = flips
                print(f"{label} reference {flips}", flush=True)
                if min(flips["whole_static_flips"], flips["whole_eager_flips"]) > 0:
                    (args.run_dir / f"reference_failure_{label}.json").write_text(json.dumps(flips))
                    raise SystemExit(f"{label}: neither whole-panel run reproduces {references[label]}: {flips}")
            for k, p in ((0, 0), (8, 8), (100, 8), (100, 0)):
                report["attention"][f"k{k}_p{p}"] = attention_mass(actor, decoder, episodes, pre.env.max_answer, k, p, corpus.slots)
            for k, z in thoughts_at.items():
                report["thoughts"][k] = slot_stats(actor, decoder, z)
                said = embedded_answers(episodes.vocab, nearest_tokens(decoder, z.float()).cpu().tolist())
                right = grade(said, episodes.answers).float().cpu().numpy()
                control = results[f"k{k}_p8"][0]
                report["thoughts"][k]["embedded"] = {"spelled": float(np.mean([a is not None for a in said])),
                                                     "right": float(right.mean()),
                                                     "right_given_emitted_wrong": float(right[control == 0].mean())}
            outcomes[label] = {name: r.tolist() for name, (r, _) in results.items()}
            if label in args.sampled:
                report["sampled"] = {}
                chunks = [np.arange(s, min(s + BENCH_CHUNK, len(episodes))) for s in range(0, len(episodes), BENCH_CHUNK)]
                for name, noise in SAMPLED.items():
                    rewards = []
                    for c, idx in enumerate(chunks):
                        gen = torch.Generator(device=device).manual_seed(bench_seed + c)
                        tokens = torch.Generator(device=device).manual_seed(DECODE_SEED_DOMAIN + bench_seed + c) if decode_sample else None
                        ro = episode_rollout(actor, decoder, episodes.select(idx), slots=corpus.slots + 100,
                                             max_answer=pre.env.max_answer, think=True, think_positions=8, std=std,
                                             generator=gen, group=args.samples, decode_generator=tokens, **noise)
                        rewards.append(ro.rewards.float().view(len(idx), args.samples).cpu())
                    rewards = torch.cat(rewards)
                    report["sampled"][name] = {"accuracy": float(rewards.mean()), "pass": float(rewards.amax(1).mean())}
                    print(f"{label} sampled {name}: {report['sampled'][name]}", flush=True)
        summary["checkpoints"][label] = report
        (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        (args.run_dir / "outcomes.json").write_text(json.dumps({"questions": episodes.questions, "cells": outcomes}))


if __name__ == "__main__":
    main()
