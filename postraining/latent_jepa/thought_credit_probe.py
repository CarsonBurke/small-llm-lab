"""Does any thought exploration family carry credit that generalizes (CUDA; queue through mlq)?

On one frozen K=100 checkpoint, MaxRL's thought score gradient under each family, answers at their means so q reads only
the thoughts: isotropic noise in every slot; a few slots only; a fixed rank-r subspace, random or the prototypes' top
principal directions. Same sigma per coordinate kept. Each family's own unbiased score, no backprop through any thought.
U-statistic dot of independent blocks (different prompts), against the same rows under weights permuted within the
prompt, the gradient's second moment, and a shadow NorMuon walk's actual q on fresh prompts. Reading rule: NOTES.md."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .step_walk import StepWalk
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .tl0_probe import GROUP, cross_dot

SCHEMA = "latent_thought_credit/v1"
SEED_DOMAIN = 0xC0ED << 40
RANK, SPARSE = 8, 5
FAMILIES = {"iso": (None, None), "sparse": (None, SPARSE), "rand": ("rand", None), "proto": ("proto", None),
            "proto_sparse": ("proto", SPARSE)}


def family_law(name: str, slots: int, k: int, prototypes: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
    """(basis (k, r) or None for all coordinates, active (K,) bool) of a family."""
    kind, sparse = FAMILIES[name]
    device = prototypes.device
    active = torch.ones(slots, dtype=torch.bool, device=device)
    if sparse is not None:
        active = torch.zeros(slots, dtype=torch.bool, device=device)
        active[torch.linspace(0, slots - 1, sparse, device=device).round().long()] = True
    if kind is None:
        return None, active
    if kind == "rand":
        draw = torch.randn(k, RANK, generator=torch.Generator().manual_seed(0), dtype=prototypes.dtype).to(device)
        return torch.linalg.qr(draw).Q, active
    centered = prototypes - prototypes.mean(0, keepdim=True)
    return torch.linalg.svd(centered, full_matrices=False).Vh[:RANK].T, active


def family_noise(basis: torch.Tensor | None, active: torch.Tensor):
    """The rollout's ``noise_map``: a thought is its mean plus the family's part of sigma eps."""
    state = {"s": 0}

    def noise_map(kind, mu, scale, eps):
        if kind != "thought":
            return mu  # answers at their means
        s = state["s"]
        state["s"] = s + 1
        if not active[s]:
            return mu
        if basis is None:
            return mu + scale * eps
        return mu + scale.mean(-1, keepdim=True) * ((eps @ basis) @ basis.T)

    return noise_map


def thought_log_prob(actions: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, basis: torch.Tensor | None,
                     active: torch.Tensor) -> torch.Tensor:
    """(B,) the family's log density of the K thoughts, up to terms without mu: mean gradient only (sigma is held)."""
    delta = actions.detach() - mu
    if basis is None:
        per = -.5 * (delta / sigma.detach()).square().sum(-1)
    else:
        per = -.5 * ((delta @ basis) / sigma.detach().mean(-1, keepdim=True)).square().sum(-1)
    return (per * active).sum(-1)


def probe(args, pre, plan, device, spec: str, name: str) -> dict:
    from .optim import split_parameters
    from .rl import ENCODER_MODULES, WEIGHT_DECAY, latent_policy

    label, positions, path = spec.split("=", 2)
    actor, std, decoder, think, _, iteration, digest = policy_at(pre, label, path, args, device)
    actor.requires_grad_(True)
    decoder.requires_grad_(False)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=think, think_positions=int(positions), static_kv=True)
    k = actor.cfg.latent_dim
    basis, active = family_law(name, think, k, decoder.prototypes.detach().float())
    parts = {"predictor_in": list(actor.predictor_in.parameters()), "mu_proj": list(actor.mu_proj.parameters()),
             **{f"L{i}": list(b.parameters()) for i, b in enumerate(actor.predictor.blocks)},
             "pos_norm": [actor.predictor.pos, *actor.predictor.norm.parameters()],
             "encoder": [p for m in ENCODER_MODULES for p in getattr(actor, m).parameters()]}
    trained = [p for ps in parts.values() for p in ps]
    sizes = [sum(p.numel() for p in ps) for ps in parts.values()]
    place, at = {}, 0
    for p in trained:
        place[id(p)] = (len(place), slice(at, at + p.numel()))
        at += p.numel()
    matrices, splits, _ = split_parameters(actor, actor.interface_layers())
    matrices = [p for p in matrices if id(p) in place]
    walk_index = [place[id(p)][0] for p in matrices]
    walk = StepWalk(matrices, splits, args.walk_lr, WEIGHT_DECAY)
    per_block = args.batches // args.blocks
    grads = torch.zeros(2, args.blocks, sum(sizes), device=device)
    first = args.start * 64
    rng = torch.Generator(device=device).manual_seed(0)
    q_seen, spent = [], 0.0

    def prompts_at(b):
        return env.train.select(plan.indices[first + b * 64:first + (b + 1) * 64])

    def rollout_q(prompts, seed):
        lattice = env.answer_lattice(prompts, GROUP, device)
        ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon, answer_noise=False,
                         noise_map=family_noise(basis, active),
                         generator=torch.Generator(device=device).manual_seed(seed))
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()

    for b in range(args.batches):
        tick = time.perf_counter()
        with torch.no_grad():
            ro, q = rollout_q(prompts_at(b), SEED_DOMAIN + b)
        co = maxrl_coefficients(q, GROUP)
        actions, _, _, _ = ro.actions()
        mu, sigma = latent_policy(actor, std, ro)
        score = thought_log_prob(actions[:, :ro.think], mu[:, :ro.think], sigma[:, :ro.think], basis, active)
        shuffle = torch.rand(len(q) // GROUP, GROUP, device=device, generator=rng).argsort(1)
        permuted = co.actor.view(-1, GROUP).gather(1, shuffle).reshape(-1)
        for side, weight in enumerate((co.actor, permuted)):
            g = torch.autograd.grad((weight.float() * score).sum() / len(q), trained, allow_unused=True, retain_graph=side == 0)
            g = [torch.zeros_like(p) if x is None else x for p, x in zip(trained, g)]
            grads[side, b // per_block] += torch.cat([x.flatten() for x in g]).float() / per_block
            if side == 0 and b < args.batches // 2:
                walk.ascend([g[i] for i in walk_index])
        spent += time.perf_counter() - tick
        q_seen.append(float(q.mean()))
    bounds = np.cumsum([0] + sizes)
    spans = {n: slice(int(lo), int(hi)) for n, lo, hi in zip(parts, bounds[:-1], bounds[1:])}
    spans["all"] = slice(0, int(bounds[-1]))
    report = {"sha256": digest, "iteration": iteration, "family": name, "q": float(np.mean(q_seen)),
              "seconds_per_batch": spent / args.batches, "dots": {}}
    for part, s in spans.items():
        dot, se = cross_dot(grads[0, :, s], grads[0, :, s])
        null, null_se = cross_dot(grads[1, :, s], grads[1, :, s])
        report["dots"][part] = {"dot": dot, "se": se, "z": dot / se if se else None, "null": null, "null_se": null_se,
                                "null_z": null / null_se if null_se else None,
                                "m2": float(grads[0, :, s].pow(2).sum(1).mean())}

    def fresh_q():
        out = []
        with torch.no_grad():
            for b in range(args.check_batches):
                _, q = rollout_q(prompts_at(args.batches + b), SEED_DOMAIN + (1 << 30) + b)
                out.append(q.clamp(0, 1).cpu())
        return torch.cat(out).numpy()

    base = fresh_q()
    report["fresh_q_base"] = float(base.mean())
    with torch.no_grad():
        kept = [p.detach().clone() for p in matrices]
        for p, s in zip(matrices, walk.shadow):
            p.copy_(s)
        report["fresh_q_walk"] = paired(fresh_q(), base, np.random.default_rng(0))
        for p, x in zip(matrices, kept):
            p.copy_(x)
    print(name, json.dumps({x: report[x] for x in ("q", "seconds_per_batch", "fresh_q_base", "fresh_q_walk")}),
          json.dumps(report["dots"]["all"]), flush=True)
    del actor, std, decoder, grads, walk
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True, help="label=positions=path")
    ap.add_argument("--think-slots", type=int, default=100)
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
    pre = load_pretrained(args.pretrain, device, arm="latent")
    plan = make_plan(TextEnv(pre.env.corpus, pre.env.max_answer).train, [pre.env.corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    summary = {"schema": SCHEMA, "checkpoint": args.checkpoint, "families": {}}
    for name in FAMILIES:
        summary["families"][name] = probe(args, pre, plan, device, args.checkpoint, name)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
