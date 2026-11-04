"""TL0: is there anything for a thought law to reach, and does K=100 learning cost K=0 (CUDA; queue through mlq)?

Part 1, a100, frozen, per-prompt oracles on unseen training prompts. J reads a law's value off the rows that selected
it, so it includes the answer noise that happened to win; R keeps each row's thoughts and redraws its answers, so the
same weights read the thoughts alone. T carries the winning noise to a same-module prompt. G shifts the thought noise's
mean, by block. Generalization from the state isn't tested here.

Part 2: the expected answer-credit score gradient (the decoder's own term touches none of these weights) under K=100
against K=0's, on the same prompts and shared weights, by an
unbiased cross-block dot (rows drawn independently), and a shadow NorMuon walk along K=100's scored on K=0's.

Late slowing: thought step distance under noise, and accuracy with later slots hidden. Reading rules: NEXT_TL0.md."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .env import TextEnv, load_pretrained
from .fm0_law_gap_probe import tilt_weights, weighted_laws
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .step_walk import StepWalk, walk_report
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_necessity import policy_at

SCHEMA = "latent_tl0/v1"
SEED_DOMAIN = 0x710 << 40
ROWS = 128
GROUP = 16
THINK = 100
POSITIONS = 8
LAMBDAS_ALL = (0.25, 0.5, 1.0, 2.0)
BLOCKS = {"first8": range(8), "first20": range(20), "last20": range(80, 100)}
TOP = ROWS // 10


def thought_map(y=None, delta=None, group: int = 1, lam: float = 0.0, slots=None):
    """A ``noise_map``. ``y`` (rows, K, k): each row's recorded thought noise. ``delta`` (P, K, k): a shift of lam delta
    on ``slots``. Answers keep their own noise."""
    slot = [0]

    def noise(kind, mu, scale, eps):
        if kind != "thought":
            return mu + scale * eps
        s = slot[0]
        slot[0] += 1
        if y is not None:
            return mu + scale * y[:, s]
        if slots is None or s in slots:
            return mu + scale * (lam * delta[:, s].repeat_interleave(group, 0) + eps)
        return mu + scale * eps
    return noise


def weighted_value(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """(P,) E[q w] / E[w] per prompt, behaviour's mean where a prompt has no weight."""
    return torch.where(w.sum(1) > 0, (q * w).sum(1) / w.sum(1).clamp(min=1e-300), q.mean(1))


def winner_similarity(y: torch.Tensor, w: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(P,) mean pairwise cosine of the top weighted rows' whole thought noise, and of as many random rows."""
    flat = torch.nn.functional.normalize(y.flatten(2), dim=-1)

    def mean_cos(index):
        v = flat.gather(1, index[..., None].expand(-1, -1, flat.shape[-1]))
        n = v.shape[1]
        return ((v @ v.transpose(1, 2)).sum((1, 2)) - n) / (n * (n - 1))
    top = w.topk(TOP, 1).indices
    rand = torch.rand(w.shape, device=w.device, generator=generator).topk(TOP, 1).indices
    return mean_cos(top), mean_cos(rand)


def cross_dot(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """(blocks, params), (blocks, params), where a's and b's draws are independent across blocks: the U-statistic of
    E[a] . E[b] over i != j, and its jackknife standard error."""
    n = a.shape[0]
    gram = (a @ b.T).double()
    off = gram.sum() - gram.trace()
    leave = torch.stack([(off - gram[i].sum() - gram[:, i].sum() + 2 * gram[i, i]) / ((n - 1) * (n - 2)) for i in range(n)])
    return float(off / (n * (n - 1))), float(((n - 1) / n * (leave - leave.mean()).pow(2).sum()).sqrt())


def part_one(args, pre, plan, device, summary, out_dir):
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    first = args.start * 64
    donors_rng = np.random.default_rng(0)
    cells = ["A0", "R", "D0", "T", "off"] + [f"G_all_{x}" for x in LAMBDAS_ALL] + [f"G_{b}_1.0" for b in BLOCKS]
    q_of = {c: [] for c in cells}
    F_of = {c: [] for c in cells}
    j_in, j_r, j_t, share, sim, sim_null, modules, steps = [], [], [], [], [], [], [], []
    seconds = {c: 0.0 for c in cells}

    def run(prompts, cell, seed, **kw):
        start = time.perf_counter()
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), **kw)
        q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(-1, ROWS)
        torch.cuda.synchronize()
        seconds[cell] += time.perf_counter() - start
        q_of[cell].append(q.mean(1).cpu())
        F_of[cell].append(maxrl_coefficients(q.reshape(-1), GROUP).any_success.view(-1, ROWS // GROUP).mean(1).cpu())
        return ro, q

    every = torch.ones(THINK, dtype=torch.bool, device=device)
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * args.prompts:first + (c + 1) * args.prompts])
            seed = SEED_DOMAIN + c * 32
            ro, q = run(prompts, "A0", seed)
            p = args.prompts
            y = ro.think_noise.view(p, ROWS, THINK, -1)
            w = tilt_weights(q)
            modules += list(prompts.modules)
            j_in.append(weighted_value(q, w).cpu())
            cols = think_columns(ro.prompt_latents.shape[1], THINK)
            recorded = ro.prompt_latents[:, cols]
            steps.append((recorded[:, 1:] - recorded[:, :-1]).norm(dim=-1).mean(0).cpu())
            _, q_r = run(prompts, "R", seed + 1, think_forced=recorded, think_override=every)
            j_r.append(weighted_value(q_r, w).cpu())
            top = w.topk(TOP, 1).indices
            share.append((q_r.gather(1, top).sum(1) / q_r.sum(1).clamp(min=1e-300)).cpu())
            real, null = winner_similarity(y, w, torch.Generator(device=device).manual_seed(seed + 2))
            sim.append(real.cpu())
            sim_null.append(null.cpu())
            # The donor prompts' behaviour, then this prompt's noise on them under this prompt's weights.
            donor = env.train.select([int(donors_rng.choice(env.by_module[m])) for m in prompts.modules])
            run(donor, "D0", seed + 3)
            _, q_t = run(donor, "T", seed + 4, noise_map=thought_map(y=ro.think_noise))
            j_t.append(weighted_value(q_t, w).cpu())
            run(prompts, "off", seed + 5, thought_noise=False)
            delta = weighted_laws(y, w)[0]
            for i, lam in enumerate(LAMBDAS_ALL):
                run(prompts, f"G_all_{lam}", seed + 6 + i, noise_map=thought_map(delta=delta, group=ROWS, lam=lam))
            for i, (name, slots) in enumerate(BLOCKS.items()):
                run(prompts, f"G_{name}_1.0", seed + 10 + i, noise_map=thought_map(delta=delta, group=ROWS, lam=1.0, slots=set(slots)))
            if c == 0:
                print("first chunk", {k: round(v, 2) for k, v in seconds.items()}, flush=True)
    rng = np.random.default_rng(0)
    arr = {c: torch.cat(v).numpy() for c, v in q_of.items()}
    Fs = {c: torch.cat(v).numpy() for c, v in F_of.items()}
    jin, jr, jt = (torch.cat(x).numpy() for x in (j_in, j_r, j_t))
    p0 = arr["A0"]
    gaussian = [c for c in cells if c.startswith("G_")]
    best = max(gaussian, key=lambda c: arr[c].mean())
    modules = np.array(modules)
    report = {"sha256": digest, "iteration": iteration, "prompts": len(p0), "p": float(p0.mean()),
              "J_in_minus_p": paired(jin, p0, rng), "J_R_minus_p": paired(jr, p0, rng),
              "R_mean_minus_p": paired(arr["R"], p0, rng), "J_in_minus_J_R": paired(jin, jr, rng),
              "donor_p": float(arr["D0"].mean()), "J_T_minus_donor_p": paired(jt, arr["D0"], rng),
              "G_star": best, "G_star_minus_p": paired(arr[best], p0, rng),
              "J_R_minus_G_star": paired(jr, arr[best], rng),
              "J_R_by_module": {m: float(jr[modules == m].mean() - p0[modules == m].mean()) for m in sorted(set(modules))},
              "cells": {c: {"q": float(arr[c].mean()), "F": float(Fs[c].mean()), "seconds": seconds[c],
                            **({} if c in ("D0", "T") else {"q_minus_A0": paired(arr[c], p0, rng), "F_minus_A0": paired(Fs[c], Fs["A0"], rng)})} for c in cells},
              "replay_top_decile_q_share": float(torch.cat(share).mean()),
              "winner_cosine": {"top": float(torch.cat(sim).mean()), "random": float(torch.cat(sim_null).mean()),
                                "minus": paired(torch.cat(sim).numpy(), torch.cat(sim_null).numpy(), rng)},
              "noised_step_distance_by_fifth": [float(part.mean()) for part in torch.stack(steps).mean(0).split(20)]}
    summary["part1"] = report
    np.savez_compressed(out_dir / "part1.npz", modules=modules, J_in=jin, J_R=jr, J_T=jt, **arr)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cells", "J_R_by_module")}), flush=True)
    # Late slowing: are later slots inert, on a dev panel, at the mean and with noised thoughts?
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, POSITIONS).panel(256, 0)
    episodes = episodes.select(np.linspace(0, len(episodes) - 1, args.late_prompts).astype(int))
    late = {}
    with torch.inference_mode():
        for name, kept in (("all", THINK), ("first50", 50), ("first20", 20)):
            hide = torch.arange(THINK, device=device) >= kept
            for mode, kw in (("mean", {}), ("noised", {"std": std, "answer_noise": False})):
                rewards = []
                for s in range(0, len(episodes), 512):
                    part = episodes.select(np.arange(s, min(s + 512, len(episodes))))
                    gen = torch.Generator(device=device).manual_seed(SEED_DOMAIN + (1 << 30) + s)
                    rewards.append(episode_rollout(actor, decoder, part, slots=THINK, max_answer=pre.env.max_answer, think=True,
                                                   think_positions=POSITIONS, hide_thoughts=hide, generator=gen, **kw).rewards.float().cpu())
                late[f"{mode}_{name}"] = torch.cat(rewards).numpy()
    summary["late"] = {k: float(v.mean()) for k, v in late.items()}
    for mode in ("mean", "noised"):
        for name in ("first50", "first20"):
            summary["late"][f"{mode}_{name}_minus_all"] = paired(late[f"{mode}_{name}"], late[f"{mode}_all"], rng)
    print(json.dumps(summary["late"]), flush=True)
    del actor, std, decoder


def part_two(args, pre, plan, device, label: str, path: str, noise_free: bool):
    from .optim import split_parameters
    from .rl import ENCODER_MODULES, WEIGHT_DECAY, latent_policy

    corpus = pre.env.corpus
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
    actor.requires_grad_(True)
    # K=0 runs on dict caches: a second static decoder here would evict K=100's and recapture every batch.
    env0 = TextEnv(corpus, pre.env.max_answer)
    env100 = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True, thought_noise=not noise_free)
    parts = {"predictor_in": list(actor.predictor_in.parameters()), "mu_proj": list(actor.mu_proj.parameters()),
             **{f"L{i}": list(b.parameters()) for i, b in enumerate(actor.predictor.blocks)},
             "pos_norm": [actor.predictor.pos, *actor.predictor.norm.parameters()],
             "encoder": [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()]}
    trained = [p for ps in parts.values() for p in ps]
    sizes = [sum(p.numel() for p in ps) for ps in parts.values()]
    per_block = args.grad_batches // args.grad_blocks
    grads = torch.zeros(2, args.grad_blocks, sum(sizes), device=device)
    place, at = {}, 0
    for p in trained:
        place[id(p)] = (len(place), slice(at, at + p.numel()))
        at += p.numel()
    matrices, splits, _ = split_parameters(actor, actor.interface_layers())
    matrices = [p for p in matrices if id(p) in place]
    walk_index = [place[id(p)][0] for p in matrices]
    walk_slices = [place[id(p)][1] for p in matrices]
    walks = [StepWalk(matrices, splits, args.walk_lr, WEIGHT_DECAY) for _ in range(2)]
    modules = {name: [i for i, p in enumerate(matrices) if any(p is q for q in ps)] for name, ps in parts.items()}
    modules = {k: v for k, v in modules.items() if v} | {"all": list(range(len(matrices)))}
    q_mean = [[], []]
    first = args.grad_start * 64
    for b in range(args.grad_batches):
        prompts = env0.train.select(plan.indices[first + b * 64:first + (b + 1) * 64])
        for side, env in enumerate((env100, env0)):
            lattice = env.answer_lattice(prompts, GROUP, device)
            with torch.no_grad():
                ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon,
                                 generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN + (1 << 32) + 2 * b + side))
                q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()
            co = maxrl_coefficients(q, GROUP)
            actions, _, _, valid = ro.actions()
            mu, sigma = latent_policy(actor, std, ro)
            answer = (P.log_prob(actions, mu, sigma) * valid)[:, ro.think:].sum(-1)
            objective = (co.actor * answer).sum() / len(q)
            g = torch.autograd.grad(objective, trained, allow_unused=True)
            g = [torch.zeros_like(p) if x is None else x for p, x in zip(trained, g)]
            grads[side, b // per_block] += torch.cat([x.flatten() for x in g]).float() / per_block
            if b < args.grad_batches // 2:
                walks[side].ascend([g[i] for i in walk_index])
            q_mean[side].append(float(q.mean()))
    bounds = np.cumsum([0] + sizes)
    report = {"sha256": digest, "iteration": iteration, "q_k100": float(np.mean(q_mean[0])), "q_k0": float(np.mean(q_mean[1])), "dots": {}}
    names = list(parts)
    spans = {n: slice(int(lo), int(hi)) for n, lo, hi in zip(names, bounds[:-1], bounds[1:])}
    spans["actor"] = slice(0, int(bounds[names.index("encoder")]))
    spans["all"] = slice(0, int(bounds[-1]))
    for name, s in spans.items():
        ab, ab_se = cross_dot(grads[0, :, s], grads[1, :, s])
        aa, aa_se = cross_dot(grads[0, :, s], grads[0, :, s])
        bb, bb_se = cross_dot(grads[1, :, s], grads[1, :, s])
        report["dots"][name] = {"k100_dot_k0": ab, "se": ab_se, "z": ab / ab_se if ab_se else None, "k100_sq": aa, "k100_sq_se": aa_se, "k0_sq": bb, "k0_sq_se": bb_se,
                                "cos": ab / (aa * bb) ** 0.5 if aa > 0 and bb > 0 else None}
    held = grads[1, args.grad_blocks // 2:]
    report["walk_against_k0"] = {"k100": walk_report(walks[0].displacement(), modules, held, walk_slices, args.walk_lr, walks[0].steps),
                                 "k0": walk_report(walks[1].displacement(), modules, held, walk_slices, args.walk_lr, walks[1].steps)}
    print(label, json.dumps(report["dots"]["actor"]), json.dumps(report["walk_against_k0"]["k100"]["all"]), json.dumps(report["walk_against_k0"]["k0"]["all"]), flush=True)
    del actor, std, decoder, grads, walks
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--noise-free", required=True)
    ap.add_argument("--start", type=int, default=26000, help="plan batch of 64 prompts part 1 starts at")
    ap.add_argument("--chunks", type=int, default=15)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--late-prompts", type=int, default=2048)
    ap.add_argument("--grad-start", type=int, default=26100)
    ap.add_argument("--grad-batches", type=int, default=96)
    ap.add_argument("--grad-blocks", type=int, default=16)
    ap.add_argument("--walk-lr", type=float, default=1e-4)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    plan = make_plan(env.train, [pre.env.corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    summary = {"schema": SCHEMA, "plan_start": args.start, "grad_start": args.grad_start}
    part_one(args, pre, plan, device, summary, args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["part1_seconds"] = time.perf_counter() - started
    print("part 1 seconds", round(summary["part1_seconds"]), flush=True)
    summary["part2"] = {"parent": part_two(args, pre, plan, device, "parent", "parent", False),
                        "noise_free_1000": part_two(args, pre, plan, device, "nf1000", args.noise_free, True)}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("seconds", round(summary["seconds"]), "peak", round(summary["peak_reserved_gib"], 2), flush=True)


if __name__ == "__main__":
    main()
