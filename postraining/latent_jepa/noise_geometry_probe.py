"""Latent scale and exploration-noise geometry at fixed weights (CUDA; queue it through mlq).

Part one measures: mean, sampled and noise RMS per coordinate at thoughts and answers, the prototypes'
scale and neighbour distances, how the noise moves the decoder (argmax flips, the Fisher matrix's
effective rank and logit variance), and how many directions the means use.

Part two reruns fresh plan batches under one-step noise geometries with common draws: every step's
noise is a fresh function of that step's eps and state, nothing is held across steps, and each cell
matches the isotropic policy's noise energy where it adds noise. It reads how far exploration reaches
(E q, within-prompt spread of q, 1 - prod(1 - q)), and how much the decoder depends on latent radius.
A frozen reach measurement is not a learning result, and these cells have no replayable score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv
from .marginal import expected_exact_match
from .sft_onepass import make_plan
from .sigma_probe import load

SEED_DOMAIN = 10 << 60
EPS = 1e-12


def rms(x: torch.Tensor) -> torch.Tensor:
    """Per-coordinate RMS of each vector (..., k)."""
    return x.square().mean(-1).sqrt()


def tangent(mu, scale, eps):
    """Isotropic noise's radial part removed from the (whitened) draw, its energy kept."""
    k = mu.shape[-1]
    unit = mu / mu.norm(dim=-1, keepdim=True).clamp_min(EPS)
    return mu + scale * (eps - (eps * unit).sum(-1, keepdim=True) * unit) * (k / (k - 1)) ** 0.5


def to_radius(y, radius):
    """y moved along its ray to ``radius`` (a scalar or (..., 1)): deterministic normalization."""
    return y * (radius / y.norm(dim=-1, keepdim=True).clamp_min(EPS))


def prototype_basis(mu, prototypes, rank: int):
    """(rows, k, rank) orthonormal span of the differences among the ``rank + 1`` likeliest tokens at mu."""
    logits = mu @ prototypes.T - prototypes.square().sum(-1) / 2
    top = logits.topk(rank + 1, dim=-1).indices
    chosen = prototypes[top]
    return torch.linalg.qr((chosen[:, 1:] - chosen[:, :1]).transpose(1, 2).double()).Q.float()


def structured(mu, scale, eps, basis, gain: float):
    """Fresh noise with covariance proportional to I + (gain^2 - 1) Q Q^T, its trace kept."""
    k, r = mu.shape[-1], basis.shape[-1]
    inside = basis @ (basis.transpose(1, 2) @ eps[..., None])
    shrink = (k / (k + (gain ** 2 - 1) * r)) ** 0.5
    return mu + scale * shrink * (eps + (gain - 1) * inside[..., 0])


def noise_cells(prototypes, radius: dict, rank: int = 4):
    """Name -> noise_map. ``radius``: each kind's isotropic mean-latent norm."""
    def iso(kind, mu, scale, eps):
        return mu + scale * eps

    def only(kind_wanted, fn):
        return lambda kind, mu, scale, eps: fn(kind, mu, scale, eps) if kind == kind_wanted else iso(kind, mu, scale, eps)

    def keep_mu_norm(kind, mu, scale, eps):
        return to_radius(mu + scale * eps, mu.norm(dim=-1, keepdim=True))

    def sphere(kind, mu, scale, eps):
        return to_radius(mu + scale * eps, radius[kind])

    def boost(gain):
        return lambda kind, mu, scale, eps: structured(mu, scale, eps, prototype_basis(mu, prototypes, rank), gain)

    cells = {"isotropic": iso, "tangent": lambda kind, mu, scale, eps: tangent(mu, scale, eps), "keep_mu_norm": keep_mu_norm, "sphere_both": sphere,
            "sphere_thought": only("thought", sphere), "sphere_answer": only("answer", sphere),
            "answer_in_token_span_x3": only("answer", boost(3.0)),
            "answer_off_token_span": only("answer", boost(0.0)),
            "no_answer_noise": lambda kind, mu, scale, eps: mu if kind == "answer" else mu + scale * eps}
    if "thought" not in radius:
        del cells["sphere_thought"]
    return cells


def fisher(mu, prototypes):
    """Per latent, the decoder's Fisher matrix in z, Cov_p(C): (tr F, effective rank tr(F)^2 / tr(F^2))."""
    p = (mu @ prototypes.T - prototypes.square().sum(-1) / 2).softmax(-1)
    mean = p @ prototypes
    f = prototypes.T @ (p[..., None] * prototypes.unsqueeze(0)) - mean[:, :, None] * mean[:, None, :]
    trace = f.diagonal(dim1=-2, dim2=-1).sum(-1)
    return trace, trace.square() / f.square().sum((-2, -1)).clamp_min(EPS)


def effective_rank(x):
    """tr(C)^2 / tr(C^2) of the covariance of (n, k) ``x``."""
    x = x - x.mean(0)
    c = x.T @ x / x.shape[0]
    return float(c.trace() ** 2 / c.square().sum())


@torch.no_grad()
def probe(args, checkpoint, device) -> dict:
    ns = argparse.Namespace(**{**vars(args), "checkpoint": checkpoint})
    pre, actor, std, decoder, slots, digest, iteration = load(ns, device)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots, static_kv=True)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=None,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    prototypes = decoder.prototypes.detach().float()
    batches = [env.train.select(plan.indices[i * args.prompts:(i + 1) * args.prompts])
               for i in range(args.start, args.start + args.batches)]

    def run(prompts, index, noise_map=None):
        lattice = env.answer_lattice(prompts, args.group, device)
        gen = torch.Generator(device=device).manual_seed(SEED_DOMAIN + index)
        ro = env.rollout(actor, decoder, prompts, std=std, generator=gen, group=args.group, horizon=lattice.horizon,
                         noise_map=noise_map)
        q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()
        return ro, q.view(-1, args.group)

    kinds = ("thought", "answer") if slots else ("answer",)
    stats = {kind: [] for kind in kinds}
    flips, margins, confidence, traces, ranks, kept = [], [], [], [], [], {kind: [] for kind in kinds}
    for b, prompts in enumerate(batches):
        ro, _ = run(prompts, b)
        actions, means, noise, valid = ro.actions()
        mask = valid.clone()
        mask[:, ro.think:] = valid[:, ro.think:]
        t, a = slice(None, ro.think), slice(ro.think, None)
        for kind, part in zip(("thought", "answer")[-len(kinds):], (t, a)[-len(kinds):]):
            on = mask[:, part]
            mu, z = means[:, part][on], actions[:, part][on]
            stats[kind].append(torch.stack([rms(mu).square().mean(), rms(z).square().mean(), rms(z - mu).square().mean(),
                                            mu.norm(dim=-1).mean(), mu.norm(dim=-1).std()]))
            kept[kind].append(mu[:: args.keep_every])
        on = mask[:, a]
        mu, z = means[:, a][on], actions[:, a][on]
        logits = mu @ prototypes.T - prototypes.square().sum(-1) / 2
        top = logits.topk(2, dim=-1).values
        margins.append((top[:, 0] - top[:, 1]))
        confidence.append(logits.softmax(-1).amax(-1))
        flips.append(((z @ prototypes.T - prototypes.square().sum(-1) / 2).argmax(-1) != logits.argmax(-1)).float())
        tr, rk = fisher(mu[:: args.keep_every], prototypes)
        traces.append(tr)
        ranks.append(rk)
    summary = {}
    for kind, values in stats.items():
        m = torch.stack(values).mean(0)
        summary[kind] = {"mu_rms": float(m[0].sqrt()), "z_rms": float(m[1].sqrt()), "noise_rms": float(m[2].sqrt()),
                         "mu_norm": float(m[3]), "mu_norm_std": float(m[4]),
                         "mean_effective_rank": effective_rank(torch.cat(kept[kind]).double())}
    dist = torch.cdist(prototypes[:: args.keep_every], prototypes)
    dist[dist == 0] = float("inf")
    sigma2 = summary["answer"]["noise_rms"] ** 2
    trace = torch.cat(traces)
    summary["decoder"] = {"vocab": prototypes.shape[0], "prototype_rms": float(rms(prototypes).mean()),
                          "prototype_norm": float(prototypes.norm(dim=-1).mean()),
                          "nearest_distance_median": float(dist.amin(1).median()),
                          "prototype_effective_rank": effective_rank(prototypes.double()),
                          "top1_prob_at_mu": float(torch.cat(confidence).mean()),
                          "top_margin_median": float(torch.cat(margins).median()),
                          "argmax_flip_rate": float(torch.cat(flips).mean()),
                          "fisher_trace_median": float(trace.median()),
                          "fisher_effective_rank_median": float(torch.cat(ranks).median()),
                          "noise_logit_var_median": float(trace.median() * sigma2)}
    radius = {kind: summary[kind]["mu_norm"] for kind in kinds}
    cells = {}
    base = None
    for name, noise_map in noise_cells(prototypes, radius).items():
        rows = [run(prompts, b, noise_map)[1] for b, prompts in enumerate(batches)]
        q = torch.cat(rows)
        out = {"q": q.mean(1), "spread": q.std(1, unbiased=False), "any": 1 - (1 - q.clamp(0, 1)).prod(1)}
        base = base or out
        cells[name] = {m: {"mean": float(v.mean()), "diff": float((v - base[m]).mean()),
                           "se": float((v - base[m]).std() / len(v) ** 0.5)} for m, v in out.items()}
    return {"checkpoint": checkpoint, "sha256": digest, "iteration": iteration, "summary": summary, "cells": cells}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, nargs="+")
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan-prefix", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--keep-every", type=int, default=8)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    for checkpoint in args.checkpoint:
        results.append(probe(args, checkpoint, device))
        (args.out / "noise_geometry.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "results": results}, indent=2))
        torch.cuda.empty_cache()
        print(json.dumps(results[-1]["summary"]), flush=True)


if __name__ == "__main__":
    main()
