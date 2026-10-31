"""Does MaxRL's direct answer gradient follow the objective (CUDA; queue through mlq)?

The rollout's marginal q is a smooth function of each answer latent, so c_i grad q_i through mu + sigma eps costs one
more lattice contraction on the replay already run: no backbone pass, no BPTT, thoughts and later inputs held at their
recorded values. It is the direct term of the reparameterized gradient only: it omits a slot's effect through the slots
after it, so it is biased, and its worth is a measurement. On one frozen checkpoint, the unbiased score gradient and this
one on the same rows: U-statistic dot on independent blocks, shadow NorMuon walks scored on held score blocks, and each
walk's actual q on fresh prompts. Reading rule: NOTES.md 2026-10-30."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .step_walk import StepWalk, walk_report
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .tl0_probe import GROUP, POSITIONS, cross_dot

SCHEMA = "latent_direct_walk/v1"
SEED_DOMAIN = 0xD1EC << 40
ESTIMATORS = ("score", "direct")


def direct_q(mu: torch.Tensor, sigma: torch.Tensor, ro, decoder, lattice) -> torch.Tensor:
    """(B,) q differentiable in the answer's (mu, sigma) at the rollout's own noise, every input to the replay held."""
    z = mu[:, ro.think:] + sigma[:, ro.think:] * ro.noise
    gap = float(((z.detach() - ro.latents) * ro.valid[..., None]).abs().max())
    if gap > 1e-3:
        raise ValueError(f"the replayed answer latents differ from the rollout's by {gap}")
    return expected_exact_match(decoder(z).float().log_softmax(-1), ro.valid, lattice)


def probe(args, pre, plan, device, spec: str) -> dict:
    from .optim import split_parameters
    from .rl import ENCODER_MODULES, WEIGHT_DECAY, latent_policy

    label, think, noise, path = spec.split("=", 3)
    think, noise_free = int(think), noise == "off"
    args.think_slots = think
    corpus = pre.env.corpus
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
    actor.requires_grad_(True)
    decoder.requires_grad_(False)
    env = TextEnv(corpus, pre.env.max_answer, think=think, think_positions=POSITIONS, static_kv=True, thought_noise=not noise_free) \
        if think else TextEnv(corpus, pre.env.max_answer)
    parts = {"predictor_in": list(actor.predictor_in.parameters()), "mu_proj": list(actor.mu_proj.parameters()),
             **{f"L{i}": list(b.parameters()) for i, b in enumerate(actor.predictor.blocks)},
             "pos_norm": [actor.predictor.pos, *actor.predictor.norm.parameters()],
             "encoder": [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()]}
    trained = [p for ps in parts.values() for p in ps]
    sizes = [sum(p.numel() for p in ps) for ps in parts.values()]
    place, at = {}, 0
    for p in trained:
        place[id(p)] = (len(place), slice(at, at + p.numel()))
        at += p.numel()
    matrices, splits, _ = split_parameters(actor, actor.interface_layers())
    matrices = [p for p in matrices if id(p) in place]
    walk_index = [place[id(p)][0] for p in matrices]
    walk_slices = [place[id(p)][1] for p in matrices]
    walks = [StepWalk(matrices, splits, args.walk_lr, WEIGHT_DECAY) for _ in ESTIMATORS]
    modules = {name: [i for i, p in enumerate(matrices) if any(p is q for q in ps)] for name, ps in parts.items()}
    modules = {k: v for k, v in modules.items() if v} | {"all": list(range(len(matrices)))}
    per_block = args.batches // args.blocks
    grads = torch.zeros(2, args.blocks, sum(sizes), device=device)
    first = args.start * 64
    extra, q_seen = 0.0, []

    def prompts_at(b):
        return env.train.select(plan.indices[first + b * 64:first + (b + 1) * 64])

    for b in range(args.batches):
        prompts = prompts_at(b)
        lattice = env.answer_lattice(prompts, GROUP, device)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon,
                             generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN + b))
            q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()
        co = maxrl_coefficients(q, GROUP)
        actions, _, _, valid = ro.actions()
        mu, sigma = latent_policy(actor, std, ro)
        answer = (P.log_prob(actions, mu, sigma) * valid)[:, ro.think:].sum(-1)
        score = torch.autograd.grad((co.actor * answer).sum() / len(q), trained, allow_unused=True, retain_graph=True)
        tick = time.perf_counter()
        direct = (co.decoder * direct_q(mu, sigma, ro, decoder, lattice)).sum() / len(q)
        extra += time.perf_counter() - tick
        pathwise = torch.autograd.grad(direct, trained, allow_unused=True)
        for side, g in enumerate((score, pathwise)):
            g = [torch.zeros_like(p) if x is None else x for p, x in zip(trained, g)]
            grads[side, b // per_block] += torch.cat([x.flatten() for x in g]).float() / per_block
            if b < args.batches // 2:
                walks[side].ascend([g[i] for i in walk_index])
        q_seen.append(float(q.mean()))
    bounds = np.cumsum([0] + sizes)
    spans = {n: slice(int(lo), int(hi)) for n, lo, hi in zip(parts, bounds[:-1], bounds[1:])}
    spans["all"] = slice(0, int(bounds[-1]))
    report = {"sha256": digest, "iteration": iteration, "think": think, "noise_free": noise_free, "q": float(np.mean(q_seen)),
              "direct_forward_seconds_per_batch": extra / args.batches, "dots": {}}
    for name, s in spans.items():
        ds, ds_se = cross_dot(grads[1, :, s], grads[0, :, s])
        ss, ss_se = cross_dot(grads[0, :, s], grads[0, :, s])
        dd, dd_se = cross_dot(grads[1, :, s], grads[1, :, s])
        report["dots"][name] = {"direct_dot_score": ds, "se": ds_se, "z": ds / ds_se if ds_se else None, "score_sq": ss, "score_sq_se": ss_se,
                                "direct_sq": dd, "direct_sq_se": dd_se, "cos": ds / (ss * dd) ** 0.5 if ss > 0 and dd > 0 else None,
                                "m2_score": float(grads[0, :, s].pow(2).sum(1).mean()), "m2_direct": float(grads[1, :, s].pow(2).sum(1).mean())}
    held = grads[0, args.blocks // 2:]
    report["walk"] = {name: walk_report(walk.displacement(), modules, held, walk_slices, args.walk_lr, walk.steps) for name, walk in zip(ESTIMATORS, walks)}

    def fresh_q(batches_seed):
        out = []
        with torch.no_grad():
            for b in range(args.check_batches):
                prompts = prompts_at(args.batches + b)
                lattice = env.answer_lattice(prompts, GROUP, device)
                ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon,
                                 generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN + (1 << 30) + b))
                out.append(expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(-1, GROUP).mean(1).cpu())
        return torch.cat(out).numpy()

    rng = np.random.default_rng(0)
    base = fresh_q(0)
    report["fresh_q"] = {"base": float(base.mean())}
    with torch.no_grad():
        for name, walk in zip(ESTIMATORS, walks):
            kept = [p.detach().clone() for p in matrices]
            for p, s in zip(matrices, walk.shadow):
                p.copy_(s)
            report["fresh_q"][name] = paired(fresh_q(0), base, rng)
            for p, k in zip(matrices, kept):
                p.copy_(k)
    print(label, json.dumps({k: report[k] for k in ("q", "fresh_q", "direct_forward_seconds_per_batch")}), json.dumps(report["dots"]["all"]), flush=True)
    del actor, std, decoder, grads, walks
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=K=on|off=path")
    ap.add_argument("--start", type=int, default=28000)
    ap.add_argument("--batches", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--check-batches", type=int, default=32)
    ap.add_argument("--walk-lr", type=float, default=1e-4)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    plan = make_plan(TextEnv(pre.env.corpus, pre.env.max_answer).train, [pre.env.corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    summary = {"schema": SCHEMA, "start": args.start, "checkpoints": {}}
    for spec in args.checkpoint:
        summary["checkpoints"][spec.split("=", 1)[0]] = probe(args, pre, plan, device, spec)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
