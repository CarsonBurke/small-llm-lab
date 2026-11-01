"""Is there resolved signal in what the direct answer gradient omits (CUDA; queue through mlq)?

The score gradient splits into the linear control l = w grad sum g_t . mu_t and the residual r = w (q - m - f) S. The
residual holds the credit of later-slot effects and of q's curvature, at most of the noise. On a frozen checkpoint, each
pair's U-statistic dot across independent blocks; r . r > 0 resolved says a coherent signal exists, and its size against
the per-batch variance gives the variance-weighted coefficient beta = s / (s + v). Reading rule: NOTES.md 2026-11-01."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import policy as P
from .env import TextEnv, load_pretrained
from .marginal import direct_q, expected_exact_match, linear_control, linear_credit
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_necessity import policy_at
from .tl0_probe import cross_dot

SCHEMA = "latent_residual_credit/v1"
SEED_DOMAIN = 0xC4EE << 40
GROUP = 16
TERMS = ("residual", "control", "direct")


def probe(args, pre, plan, env, device, spec: str) -> dict:
    from .rl import latent_policy

    label, path = spec.split("=", 1)
    args.think_slots = 0
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
    actor.requires_grad_(True)
    decoder.requires_grad_(False)
    trained = [p for p in actor.parameters() if p.requires_grad]
    size = sum(p.numel() for p in trained)
    per_block = args.batches // args.blocks
    grads = torch.zeros(len(TERMS), args.blocks, size, device=device)

    def flat(objective, retain):
        g = torch.autograd.grad(objective, trained, allow_unused=True, retain_graph=retain)
        return torch.cat([(torch.zeros_like(p) if x is None else x).flatten() for p, x in zip(trained, g)]).float()

    for b in range(args.batches):
        prompts = env.train.select(plan.indices[args.start * 64 + b * 64:args.start * 64 + (b + 1) * 64])
        lattice = env.answer_lattice(prompts, GROUP, device)
        single = env.answer_lattice(prompts, 1, device)
        generator = torch.Generator(device=device).manual_seed(SEED_DOMAIN + b)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon, generator=generator)
            q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1)
            at_mean = env.rollout(actor, decoder, prompts, std=None, group=1, horizon=single.horizon, generator=generator)
        z = at_mean.latents.detach().requires_grad_(True)
        g, = torch.autograd.grad(expected_exact_match(decoder(z).float().log_softmax(-1), at_mean.valid, single).sum(), z)
        g = g.repeat_interleave(GROUP, 0)
        co = maxrl_coefficients(q, GROUP)
        w = (GROUP * co.decoder).float()
        mu, sigma = latent_policy(actor, std, ro)
        actions, _, _, valid = ro.actions()
        f = linear_credit(g, sigma.detach()[:, ro.think:] * ro.noise, ro.valid)
        coefficient = (w.double() * (q - co.level - f.double())).float()
        answer = (P.log_prob(actions, mu, sigma) * valid)[:, ro.think:].sum(-1)
        parts = [(coefficient * answer).mean(), (w * linear_control(mu[:, ro.think:], g, ro.valid).float()).mean(),
                 (w * direct_q(mu, sigma.detach(), ro, decoder, lattice).float()).mean()]
        for i, part in enumerate(parts):
            grads[i, b // per_block] += flat(part, i < len(parts) - 1) / per_block
    report = {"sha256": digest, "iteration": iteration, "per_block": per_block, "dots": {}, "m2": {}}
    for i, a in enumerate(TERMS):
        report["m2"][a] = float(grads[i].pow(2).sum(1).mean())
        for j in range(i, len(TERMS)):
            dot, se = cross_dot(grads[i], grads[j])
            report["dots"][f"{a}.{TERMS[j]}"] = {"dot": dot, "se": se, "z": dot / se if se else None}
    signal = report["dots"]["residual.residual"]["dot"]
    report["beta_per_batch"] = max(signal, 0.0) / max(max(signal, 0.0) + (report["m2"]["residual"] - signal) * per_block, 1e-30)
    print(label, json.dumps(report), flush=True)
    del actor, std, decoder, grads
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--start", type=int, default=28000)
    ap.add_argument("--batches", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    plan = make_plan(env.train, [pre.env.corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    summary = {"schema": SCHEMA, "group": GROUP, "checkpoints": {}}
    for spec in args.checkpoint:
        summary["checkpoints"][spec.split("=", 1)[0]] = probe(args, pre, plan, env, device, spec)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["seconds"] = time.perf_counter() - started
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
