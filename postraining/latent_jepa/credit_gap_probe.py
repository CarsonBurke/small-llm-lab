"""How much of q's total derivative does the direct term miss on a draft checkpoint (CUDA; queue through mlq)?

Sizes the credit any through-time method (forward sensitivity, RTRL) could add, by computing none: q's total directional
derivative is a central difference of noise-free rollouts along random directions, the direct term's is its gradient
dotted with them. A third reading holds the thoughts at their base values, so total minus held is the credit that crosses
a thought; held minus direct is the answer chain's. Directions are Rademacher scaled by each matrix's RMS, and leave the
gates out. With gates zeroed the emit reads no thought, so total minus held must vanish: the control. Gates forced open is
the positive control. This reads the emit's q only, not the drafts'."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .marginal import direct_q
from .text import think_columns
from .think_necessity import policy_at

SCHEMA = "latent_credit_gap/v1"
CHUNK = 256


def main(argv=None):
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--directions", type=int, default=64)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--open-gain", type=float, default=.2)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "args": {k: str(v) for k, v in vars(args).items()}, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        contract = torch.load(path, map_location="cpu", weights_only=False)["contract"]["think"]
        layout = contract["drafts"]
        actor, std, decoder, slots, _, iteration, digest = policy_at(pre, label, path, args, device, refuse_drafts=False)
        env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots, think_positions=contract.get("positions", 0), own_thought_rows=True,
                      draft_period=layout["closers"] + layout["width"], thought_noise=False, static_kv=True)
        rng = np.random.default_rng(0)
        prompts = env.train.select(rng.choice(len(env.train), args.rows, replace=False))
        blocks = list(actor.predictor.blocks)
        gates = {id(p) for b in blocks for p in (b.gate_w, b.gate_b)}
        named = [p for p in (*actor.predictor.parameters(), *actor.predictor_in.parameters(), *actor.mu_proj.parameters()) if id(p) not in gates]
        report = {"sha256": digest, "iteration": iteration, "parameters": {
            "direction_dim": sum(p.numel() for p in named), "actor_total": sum(p.numel() for p in actor.parameters()),
            "gates": sum(p.numel() for b in blocks for p in (b.gate_w, b.gate_b)), "encoder_and_other": 0}}
        report["parameters"]["encoder_and_other"] = report["parameters"]["actor_total"] - report["parameters"]["direction_dim"] - report["parameters"]["gates"]
        scales = [p.detach().square().mean().sqrt() for p in named]
        gates_trained = [(b.gate_w.detach().clone(), b.gate_b.detach().clone()) for b in blocks]

        every = torch.ones(slots, dtype=torch.bool, device=device)

        def q_of(thoughts: list | None = None, keep: list | None = None) -> float:
            total = 0.
            with torch.inference_mode():
                for c, at in enumerate(range(0, args.rows, CHUNK)):
                    part = prompts.select(np.arange(at, min(at + CHUNK, args.rows)))
                    lattice = env.answer_lattice(part, 1, device)
                    forced = {} if thoughts is None else {"think_forced": thoughts[c], "think_override": every}
                    ro = env.rollout(actor, decoder, part, std=None, horizon=lattice.horizon, answer_noise=True, **forced)
                    if keep is not None:
                        keep.append(ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)].clone())
                    mu = ro.actions()[1]
                    total += float(direct_q(mu, torch.ones_like(mu), ro, decoder, lattice).double().sum())
            return total / args.rows

        def set_gates(mode: str):
            for b, (w, g) in zip(blocks, gates_trained):
                b.gate_w.data.copy_(w if mode == "trained" else torch.zeros_like(w))
                b.gate_b.data.copy_(g if mode == "trained" else torch.full_like(g, args.open_gain if mode == "open" else 0.))

        for mode in ("trained", "zeroed", "open"):
            set_gates(mode)
            for p in named:
                p.requires_grad_(True)
            grads = [torch.zeros_like(p) for p in named]
            for at in range(0, args.rows, CHUNK):
                part = prompts.select(np.arange(at, min(at + CHUNK, args.rows)))
                lattice = env.answer_lattice(part, 1, device)
                with torch.no_grad():
                    ro = env.rollout(actor, decoder, part, std=None, horizon=lattice.horizon, answer_noise=True)
                mu, sigma = latent_policy(actor, std, ro)
                loss = direct_q(mu, sigma.detach(), ro, decoder, lattice).double().sum() / args.rows
                for g, x in zip(grads, torch.autograd.grad(loss, named)):
                    g += x
                del mu, sigma, loss, ro
            for p in named:
                p.requires_grad_(False)
            recorded = []
            base, total, held, direct, fine = q_of(keep=recorded), [], [], [], []
            for d in range(args.directions):
                gen = torch.Generator(device=device).manual_seed((0xC6 << 40) + d)
                v = [s * (2. * torch.randint(0, 2, p.shape, device=device, generator=gen, dtype=p.dtype) - 1.) for p, s in zip(named, scales)]
                direct.append(float(sum((g.double() * x.double()).sum() for g, x in zip(grads, v))))
                def diff(eps, thoughts=None):
                    for p, x in zip(named, v):
                        p.data.add_(eps * x)
                    up = q_of(thoughts)
                    for p, x in zip(named, v):
                        p.data.add_(-2 * eps * x)
                    down = q_of(thoughts)
                    for p, x in zip(named, v):
                        p.data.add_(eps * x)
                    return (up - down) / (2 * eps)
                total.append(diff(args.eps))
                held.append(diff(args.eps, recorded))
                if d < 12:
                    fine.append((total[-1], diff(args.eps / 3)))
            t, h, a = np.array(total), np.array(held), np.array(direct)
            boot = rng.integers(0, len(t), (4000, len(t)))
            cos = (t[boot] * a[boot]).sum(1) / np.sqrt((t[boot] ** 2).sum(1) * (a[boot] ** 2).sum(1))
            missed = ((t[boot] - a[boot]) ** 2).sum(1) / (t[boot] ** 2).sum(1)
            crossing = ((t[boot] - h[boot]) ** 2).sum(1) / (t[boot] ** 2).sum(1)
            f = np.array(fine)
            report[mode] = {"q": base, "total_rms": float(np.sqrt((t ** 2).mean())), "held_rms": float(np.sqrt((h ** 2).mean())), "direct_rms": float(np.sqrt((a ** 2).mean())),
                            "thought_credit_rms": float(np.sqrt(((t - h) ** 2).mean())),
                            "thought_share": [float(((t - h) ** 2).sum() / (t ** 2).sum()), *map(float, np.quantile(crossing, (.025, .975)))],
                            "cos": [float((t * a).sum() / np.sqrt((t ** 2).sum() * (a ** 2).sum())), *map(float, np.quantile(cos, (.025, .975)))],
                            "missed_share": [float(((t - a) ** 2).sum() / (t ** 2).sum()), *map(float, np.quantile(missed, (.025, .975)))],
                            "fd_step_agreement": float(np.corrcoef(f[:, 0], f[:, 1])[0, 1]), "fd_step_rms_gap": float(np.sqrt(((f[:, 0] - f[:, 1]) ** 2).mean()))}
            print(label, mode, json.dumps(report[mode]), flush=True)
        print(label, "parameters", json.dumps(report["parameters"]), flush=True)
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
