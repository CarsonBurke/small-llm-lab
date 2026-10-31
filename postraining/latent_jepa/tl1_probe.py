"""TL1: does TL0's winner-replay value live on a region or on exact noise (CUDA; queue through mlq)?

Frozen a100, per-prompt oracles. Each row keeps its original weight and replays a blend of its thought noise with fresh
noise (e the fresh amplitude, correlation with the row sqrt(1 - e^2)), or its noise in the first slots only, under
fresh answer noise. Every read has a null: the same rows and replay under the weights permuted within the prompt, so
equal concentration and no selection. A law can reach a region; it can't reach points
in 6400 dimensions out of 128 samples. Reading rule: NOTES.md 2026-10-30."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .fm0_law_gap_probe import tilt_weights, weighted_laws
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK, thought_map, weighted_value

SCHEMA = "latent_tl1/v1"
SEED_DOMAIN = 0x711 << 40
BLENDS = (0.3, 0.6, 0.8, 0.95)
PREFIXES = (8, 20)
LAMBDAS = (2.0, 4.0, 8.0)


def permuted(w: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """(P, G) weights shuffled within each prompt: the same concentration, no relation to the rows."""
    return w.gather(1, torch.rand(w.shape, generator=generator, device=w.device).argsort(1))


def replay_map(y: torch.Tensor, blend: float = 0.0, prefix: int | None = None):
    """A ``noise_map``. Each row's thought noise blended with fresh eps at unit variance, or kept only in the first
    ``prefix`` slots. Answers keep their own noise."""
    slot = [0]
    keep = (1 - blend**2) ** 0.5

    def noise(kind, mu, scale, eps):
        if kind != "thought":
            return mu + scale * eps
        s = slot[0]
        slot[0] += 1
        if prefix is not None:
            return mu + scale * (y[:, s] if s < prefix else eps)
        return mu + scale * (keep * y[:, s] + blend * eps)
    return noise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=26200)
    ap.add_argument("--chunks", type=int, default=15)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    first = args.start * 64
    replays = ["R"] + [f"blend_{e}" for e in BLENDS] + [f"prefix_{n}" for n in PREFIXES]
    gaussians = [f"G_{x}" for x in LAMBDAS]
    gaussians += [f"{name}_null" for name in gaussians]
    weighted = {c: [] for c in replays}
    nulls = {c: [] for c in replays}
    means = {c: [] for c in ["A0", *replays, *gaussians]}
    Fs = {c: [] for c in means}

    def run(prompts, cell, seed, **kw):
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), **kw)
        q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(-1, ROWS)
        means[cell].append(q.mean(1).cpu())
        Fs[cell].append(maxrl_coefficients(q.reshape(-1), GROUP).any_success.view(-1, ROWS // GROUP).mean(1).cpu())
        return ro, q

    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * args.prompts:first + (c + 1) * args.prompts])
            seed = SEED_DOMAIN + c * 32
            ro, q = run(prompts, "A0", seed)
            y = ro.think_noise
            w = tilt_weights(q)
            shuffled = permuted(w, torch.Generator(device=device).manual_seed(seed + 30))
            cells = {"R": replay_map(y), **{f"blend_{e}": replay_map(y, blend=e) for e in BLENDS},
                     **{f"prefix_{n}": replay_map(y, prefix=n) for n in PREFIXES}}
            for i, (name, noise_map) in enumerate(cells.items()):
                _, replayed = run(prompts, name, seed + 1 + i, noise_map=noise_map)
                weighted[name].append(weighted_value(replayed, w).cpu())
                nulls[name].append(weighted_value(replayed, shuffled).cpu())
            flat = y.view(args.prompts, ROWS, THINK, -1)
            delta, delta_null = weighted_laws(flat, w)[0], weighted_laws(flat, shuffled)[0]
            for i, lam in enumerate(LAMBDAS):
                run(prompts, f"G_{lam}", seed + 10 + i, noise_map=thought_map(delta=delta, group=ROWS, lam=lam))
                run(prompts, f"G_{lam}_null", seed + 20 + i, noise_map=thought_map(delta=delta_null, group=ROWS, lam=lam))
    rng = np.random.default_rng(0)
    base = torch.cat(means["A0"]).numpy()
    baseF = torch.cat(Fs["A0"]).numpy()
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "prompts": len(base), "p": float(base.mean()),
               "plan_start": args.start, "J_minus_null": {}, "null_minus_p": {}, "J_minus_p": {}, "mean_minus_p": {}, "gaussian": {}, "gaussian_minus_null": {}}
    arrays = {"A0": base}
    for name in replays:
        j = torch.cat(weighted[name]).numpy()
        arrays[f"J_{name}"] = j
        null = torch.cat(nulls[name]).numpy()
        arrays[f"null_{name}"] = null
        summary["J_minus_null"][name] = paired(j, null, rng)
        summary["null_minus_p"][name] = paired(null, base, rng)
        summary["J_minus_p"][name] = paired(j, base, rng)
        summary["mean_minus_p"][name] = paired(torch.cat(means[name]).numpy(), base, rng)
    for name in gaussians:
        x, f = torch.cat(means[name]).numpy(), torch.cat(Fs[name]).numpy()
        summary["gaussian"][name] = {"q": paired(x, base, rng), "F": paired(f, baseF, rng)}
    for lam in LAMBDAS:
        x, f = torch.cat(means[f"G_{lam}"]).numpy(), torch.cat(Fs[f"G_{lam}"]).numpy()
        xn, fn = torch.cat(means[f"G_{lam}_null"]).numpy(), torch.cat(Fs[f"G_{lam}_null"]).numpy()
        summary["gaussian_minus_null"][f"G_{lam}"] = {"q": paired(x, xn, rng), "F": paired(f, fn, rng)}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    np.savez_compressed(args.out / "per_prompt.npz", **arrays)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
