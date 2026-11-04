"""FM0: how much of a one-step tilt's value do Gaussian, per-slot and joint noise laws reach (CUDA; queue through mlq).

Frozen K=0 policy, training prompts past what it has seen, per-prompt oracles: a law is fit to one prompt's 128 rows,
weighted by w_i = (N a_i)+ from ``maxrl_coefficients`` on 8 groups of 16, in noise coordinates y, and redrawn. Gold
enters only through q on training prompts. No law here is deployable, and none says anything about generalizing from h.

J reads the tilt's value off the same rows; A1, A2 and A3 redraw fresh rows, so pool noise lowers them and not J, and
the J gaps are upper bounds. Reading rule: research lead's review_fm1.md section 6."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import TextEnv, load_pretrained
from .marginal import AnswerLattice, expected_exact_match, reference
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at

SCHEMA = "latent_fm0_law_gap/v1"
SEED_DOMAIN = 0xF30 << 40
ROWS = 128
GROUP = 16
LAMBDAS = (0.25, 0.5, 1.0)


def tilt_weights(q: torch.Tensor) -> torch.Tensor:
    """(P, G) q, consecutive groups per prompt: w_i = (N a_i)+, the positive part of MaxRL's coefficient."""
    p, g = q.shape
    return (GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(p, g)).clamp(min=0)


def weighted_laws(y: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(P, G, A, k) noise, (P, G) weights: per prompt and slot the weighted mean and diagonal variance, and (P, G) the
    normalized weights. A prompt with no weight keeps the behaviour law: mean 0, variance 1, uniform pool."""
    total = w.sum(1, keepdim=True)
    empty = total <= 0
    norm = torch.where(empty, torch.full_like(w, 1 / w.shape[1]), w / total.clamp(min=1e-300))
    n = norm[:, :, None, None].to(y.dtype)
    mean = (n * y).sum(1)
    var = (n * (y - mean[:, None]) ** 2).sum(1)
    hollow = empty[:, 0, None, None]
    return mean.masked_fill(hollow, 0), var.masked_fill(hollow, 1), norm


def gaussian_map(delta: torch.Tensor, var: torch.Tensor | None, group: int, lam: float):
    """y = lam delta + sqrt(var) eps per slot, ``var`` None for unit variance: a ``noise_map``."""
    slot = [0]

    def noise(kind, mu, scale, eps):
        j = slot[0]
        slot[0] += 1
        d = delta[:, j].repeat_interleave(group, 0)
        s = 1.0 if var is None else var[:, j].sqrt().repeat_interleave(group, 0)
        return mu + scale * (lam * d + s * eps)
    return noise


def resample_map(y: torch.Tensor, norm: torch.Tensor, generator: torch.Generator):
    """Each slot redraws from its own weighted pool, independently across slots: a free-form factorized ``noise_map``."""
    slot = [0]
    p, g = norm.shape

    def noise(kind, mu, scale, eps):
        j = slot[0]
        slot[0] += 1
        index = torch.multinomial(norm.float(), g, replacement=True, generator=generator)
        return mu + scale * y[torch.arange(p, device=y.device)[:, None], index, j].reshape(p * g, -1)
    return noise


def cross_slot(y: torch.Tensor, delta: torch.Tensor, norm: torch.Tensor, valid: torch.Tensor, generator: torch.Generator):
    """(P,) mean weighted correlation of consecutive slots' noise along each slot's delta, and the same with one side
    permuted across rows. NaN for a prompt with one slot or no spread."""
    unit = F.normalize(delta, dim=-1)
    a = (y * unit[:, None]).sum(-1)
    perm = torch.randperm(a.shape[1], device=y.device, generator=generator)

    def corr(x, z):
        n = norm[..., None]
        x = x - (n * x).sum(1, keepdim=True)
        z = z - (n * z).sum(1, keepdim=True)
        return (n * x * z).sum(1) / ((n * x**2).sum(1) * (n * z**2).sum(1)).sqrt().clamp(min=1e-12)
    pairs = (valid[:, :-1] & valid[:, 1:]).to(a.dtype)
    live = (unit.abs().sum(-1)[:, :-1] > 0) & (unit.abs().sum(-1)[:, 1:] > 0)
    pairs = pairs * live
    count = pairs.sum(1)

    def mean(c):
        return torch.where(count > 0, (c * pairs).sum(1) / count.clamp(min=1), torch.full_like(count, float("nan")))
    return mean(corr(a[:, :, :-1], a[:, :, 1:])), mean(corr(a[:, :, :-1], a[:, perm][:, :, 1:]))


def best_path(logp: torch.Tensor, valid: torch.Tensor, lattice: AnswerLattice) -> torch.Tensor:
    """``reference`` with max for sum: (B,) the probability of the row's single likeliest spelling of the gold."""
    rows, slots, _ = logp.shape
    edge_p = logp.gather(-1, lattice.token[:, None, :].expand(rows, slots, -1)).double().exp() * lattice.edge[:, None, :]
    stop_p = logp[..., lattice.end_answer].double().exp()
    offsets = lattice.max_length + 1
    alpha = F.one_hot(torch.zeros(rows, dtype=torch.long, device=logp.device), offsets).double()
    best = torch.zeros(rows, dtype=torch.float64, device=logp.device)
    full = lattice.length[:, None]
    for j in range(slots):
        live = valid[:, j]
        best = torch.maximum(best, torch.where(live, alpha.gather(1, full)[:, 0] * stop_p[:, j], 0.0))
        step = torch.zeros_like(alpha).scatter_reduce(1, lattice.dst, alpha.gather(1, lattice.src) * edge_p[:, j], "amax")
        alpha = torch.where(live[:, None], step, torch.zeros_like(step))
    return best


def path_counts(lattice: AnswerLattice, slots: int) -> torch.Tensor:
    """(B,) how many spellings of the gold fit ``slots``: the lattice's sum with every probability 1."""
    rows = lattice.length.shape[0]
    logp = torch.zeros(rows, slots, int(lattice.token.max()) + 1 if lattice.end_answer <= int(lattice.token.max())
                       else lattice.end_answer + 1, device=lattice.length.device)
    return reference(logp, torch.ones(rows, slots, dtype=torch.bool, device=logp.device), lattice)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--start", type=int, default=23000, help="plan batch of 64 prompts this probe starts at")
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--path-chunks", type=int, default=10)
    ap.add_argument("--think-slots", type=int, default=0)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "t0", args.checkpoint, args, device)
    plan = make_plan(env.train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one this policy trained on")
    first = args.start * 64
    if args.start < contract["prefix"]["size"] // 64 + iteration:
        raise SystemExit("--start reaches batches the policy has seen")
    if first + args.chunks * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few prompts after --start")
    torch.cuda.reset_peak_memory_stats()
    cells = ["A0", "A0n"] + [f"A1_{lam}" for lam in LAMBDAS] + [f"A2_{lam}" for lam in LAMBDAS] + ["A3"]
    out = {c: {"q": [], "F": [], "any": []} for c in cells}
    ceiling, ceiling_q, modules, along, null, within = [], [], [], [], [], {"std": [], "skew": [], "top_share": []}
    paths, best_share, cell_seconds = [], [], {c: 0.0 for c in cells}

    def run(prompts, lattice, cell, seed, **kwargs):
        start = time.perf_counter()
        ro = env.rollout(actor, decoder, prompts, std=std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), **kwargs)
        logp = decoder(ro.latents).float().log_softmax(-1)
        q = expected_exact_match(logp, ro.valid, lattice).double().clamp(0, 1).view(-1, ROWS)
        torch.cuda.synchronize()
        cell_seconds[cell] += time.perf_counter() - start
        out[cell]["q"].append(q.mean(1).cpu())
        out[cell]["F"].append(maxrl_coefficients(q.reshape(-1), GROUP).any_success.view(-1, ROWS // GROUP).mean(1).cpu())
        out[cell]["any"].append((-torch.expm1(torch.log1p(-q.clamp(max=1 - 1e-12)).sum(1))).cpu())
        return ro, q, logp

    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * args.prompts:first + (c + 1) * args.prompts])
            lattice = env.answer_lattice(prompts, ROWS, device)
            seed = SEED_DOMAIN + c * 16
            ro, q, logp = run(prompts, lattice, "A0", seed)
            p, a = args.prompts, ro.noise.shape[1]
            y = ro.noise.view(p, ROWS, a, -1)
            w = tilt_weights(q)
            delta, var, norm = weighted_laws(y, w)
            ceiling.append(torch.where(w.sum(1) > 0, (q * w).sum(1) / w.sum(1).clamp(min=1e-300), q.mean(1)).cpu())
            ceiling_q.append(torch.where(q.sum(1) > 0, (q**2).sum(1) / q.sum(1).clamp(min=1e-300), q.mean(1)).cpu())
            modules += list(prompts.modules)
            run(prompts, lattice, "A0n", seed + 1, answer_noise=False)
            for i, lam in enumerate(LAMBDAS):
                run(prompts, lattice, f"A1_{lam}", seed + 2 + i, noise_map=gaussian_map(delta, None, ROWS, lam))
                run(prompts, lattice, f"A2_{lam}", seed + 5 + i, noise_map=gaussian_map(delta, var, ROWS, lam))
            run(prompts, lattice, "A3", seed + 8,
                noise_map=resample_map(y, norm, torch.Generator(device=device).manual_seed(seed + 9)))
            valid = ro.valid.view(p, ROWS, a)[:, 0]
            real, permuted = cross_slot(y, delta, norm, valid, torch.Generator(device=device).manual_seed(seed + 10))
            along.append(real.cpu())
            null.append(permuted.cpu())
            mean, sd = q.mean(1, keepdim=True), q.std(1, keepdim=True)
            within["std"].append(sd[:, 0].cpu())
            within["skew"].append((((q - mean) / sd.clamp(min=1e-12)) ** 3).mean(1).cpu())
            top = q.topk(ROWS // 10, 1).values.sum(1)
            within["top_share"].append((top / q.sum(1).clamp(min=1e-300)).cpu())
            if c < args.path_chunks:
                paths.append(path_counts(lattice, a).view(p, ROWS)[:, 0].cpu())
                share = best_path(logp, ro.valid, lattice).view(p, ROWS).sum(1) / q.sum(1).clamp(min=1e-300)
                best_share.append(share.cpu())
            if c == 0:
                print("first chunk", {k: round(v, 3) for k, v in cell_seconds.items()}, flush=True)

    modules = np.array(modules)
    rng = np.random.default_rng(0)
    metrics = {c: {k: torch.cat(v).numpy() for k, v in cell.items()} for c, cell in out.items()}
    j, jq = torch.cat(ceiling).numpy(), torch.cat(ceiling_q).numpy()
    base = metrics["A0"]
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "prompts": len(j), "rows": ROWS,
               "plan_prompts": [first, first + len(j)], "J": float(j.mean()), "J_q": float(jq.mean()),
               "J_minus_p": paired(j, base["q"], rng), "cells": {}}
    for c, m in metrics.items():
        summary["cells"][c] = {"q": float(m["q"].mean()), "F": float(m["F"].mean()), "any": float(m["any"].mean()),
                               "q_minus_A0": paired(m["q"], base["q"], rng), "F_minus_A0": paired(m["F"], base["F"], rng),
                               "any_minus_A0": paired(m["any"], base["any"], rng),
                               "J_minus_cell": paired(j, m["q"], rng), "seconds": cell_seconds[c],
                               "modules": {x: float(m["q"][modules == x].mean() - base["q"][modules == x].mean()) for x in sorted(set(modules))}}
    gaussian = [c for c in cells if c[:2] in ("A1", "A2")]
    best = max(gaussian, key=lambda c: metrics[c]["q"].mean())
    summary["G_star"] = best
    summary["J_minus_G"] = paired(j, metrics[best]["q"], rng)
    summary["A3_minus_G"] = paired(metrics["A3"]["q"], metrics[best]["q"], rng)
    summary["G_minus_noise_off"] = paired(metrics[best]["q"], metrics["A0n"]["q"], rng)
    real, permuted = torch.cat(along).numpy(), torch.cat(null).numpy()
    both = np.isfinite(real) & np.isfinite(permuted)
    summary["cross_slot"] = {"prompts": int(both.sum()), "real": float(real[both].mean()), "null": float(permuted[both].mean()),
                             "real_minus_null": paired(real[both], permuted[both], rng)}
    summary["within_prompt_q"] = {k: float(torch.cat(v).nan_to_num().mean()) for k, v in within.items()}
    counts = torch.cat(paths).numpy()
    hit = base["q"][:len(counts)] > 0
    summary["paths"] = {"prompts": len(counts), "more_than_one": float((counts > 1).mean()),
                        "best_path_q_share": float(torch.cat(best_share).numpy()[hit].mean())}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    np.savez_compressed(args.out / "per_prompt.npz", modules=modules, J=j, J_q=jq,
                        **{f"{c}_{k}": v for c, m in metrics.items() for k, v in m.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}), flush=True)


if __name__ == "__main__":
    main()
