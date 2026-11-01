"""How much of a prompt's answer-noise q variance is first order in the noise (CUDA; queue through mlq)?

g_t = d q / d z_t at the prompt's mean rollout, other slots held. f_i = sum_t g_t . sigma_it eps_it depends on row i's
noise alone, so (q_i - f_i) S_i + sum_t g_t . mu_t(h_it) is unbiased for the score gradient, costs one mean rollout and
one lattice gradient, and keeps the cross-slot credit the direct term omits, without differentiating across a slot. It
is worth building only if f removes much of q's within-prompt variance. Reading rule: NOTES.md 2026-11-01."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_necessity import policy_at

SCHEMA = "latent_linear_credit/v1"
SEED_DOMAIN = 0xC4ED << 40
GROUP = 16


def explained(y: torch.Tensor, f: torch.Tensor, w: torch.Tensor) -> dict:
    """R^2 of within-prompt (P, N) y on f, weights w, at coefficient 1 and at the pooled best coefficient."""
    y, f = y - y.mean(1, keepdim=True), f - f.mean(1, keepdim=True)
    yy, ff, fy = (w * y * y).sum(), (w * f * f).sum(), (w * f * y).sum()
    return {"unit": float(1 - (w * (y - f).square()).sum() / yy), "best": float(fy.square() / (ff * yy)),
            "best_coefficient": float(fy / ff), "per_prompt": yy.item() / len(y)}


def probe(args, pre, plan, env, device, spec: str) -> dict:
    from .rl import latent_policy

    label, path = spec.split("=", 1)
    args.think_slots = 0
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
    ys, fs, ws = [], [], []
    for b in range(args.batches):
        prompts = env.train.select(plan.indices[args.start * 64 + b * 64:args.start * 64 + (b + 1) * 64])
        lattice = env.answer_lattice(prompts, GROUP, device)
        single = env.answer_lattice(prompts, 1, device)
        generator = torch.Generator(device=device).manual_seed(SEED_DOMAIN + b)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon, generator=generator)
            q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1)
            sigma = latent_policy(actor, std, ro)[1]
            mean = env.rollout(actor, decoder, prompts, std=None, answer_noise=False, group=1, horizon=single.horizon, generator=generator)
        z = mean.latents.detach().requires_grad_(True)
        at_mean = expected_exact_match(decoder(z).float().log_softmax(-1), mean.valid, single)
        g, = torch.autograd.grad(at_mean.sum(), z)
        step = (g.repeat_interleave(GROUP, 0) * sigma[:, ro.think:] * ro.noise * ro.valid[..., None]).sum((1, 2)).double()
        ys.append(q.view(-1, GROUP))
        fs.append(step.view(-1, GROUP))
        ws.append(maxrl_coefficients(q, GROUP).decoder.view(-1, GROUP).square() * GROUP**2)
    y, f, w = torch.cat(ys), torch.cat(fs), torch.cat(ws)
    live = (y.amax(1) - y.amin(1)) > 1e-3
    report = {"sha256": digest, "iteration": iteration, "q": y.mean().item(), "prompts": len(y), "live_fraction": live.double().mean().item(),
              "plain": explained(y, f, torch.ones_like(y)), "maxrl_weighted": explained(y, f, w),
              "live_maxrl_weighted": explained(y[live], f[live], w[live])}
    print(label, json.dumps(report), flush=True)
    del actor, std, decoder
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--start", type=int, default=28000)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    plan = make_plan(env.train, [pre.env.corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    summary = {"schema": SCHEMA, "group": GROUP, "checkpoints": {spec.split("=", 1)[0]: probe(args, pre, plan, env, device, spec) for spec in args.checkpoint}}
    summary["seconds"] = time.perf_counter() - started
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
