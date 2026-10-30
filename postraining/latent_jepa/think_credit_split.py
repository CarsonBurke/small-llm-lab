"""How a think run's MaxRL actor gradient divides between thought and answer actions, at fixed weights
(CUDA; queue it through mlq).

Each cell is a checkpoint at a layout of K thoughts. On the same rows, the trained estimator ``all``
(J15, every action's score times a_i) is split into ``answer``, the answer actions' scores, and
``thought``, the thoughts' scores. Gram U-statistics over independent blocks give each part's expected
gradient, noise and overlap, so: how much of the noise do K scored thoughts add, and how much of the
signal do they carry? The parent at K = 0, 8, 100 changes only the layout; a trained checkpoint at its
own layout shows the same at later weights. Fixed-weight noise is not learning."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import policy as P
from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .q_credit_probe import gram_matrix, summary, u_statistics
from .sft_onepass import make_plan
from .think_necessity import policy_at

SCHEMA = "latent_think_credit_split/v1"
SEED_DOMAIN = 0x7C5D << 40
NAMES = ("all", "answer", "thought")


def split_objectives(logprob: torch.Tensor, coefficient: torch.Tensor, think: int, rows: int):
    """(answer, thought) objectives of (B, K + A) ``logprob`` and (B,) coefficients: they sum to the
    trained objective."""
    weighted = coefficient[:, None] * logprob
    return weighted[:, think:].sum() / rows, weighted[:, :think].sum() / rows


def probe(args, pre, label: str, path: str, k: int, device) -> dict:
    from .rl import ACTOR_MODULES, ENCODER_MODULES, latent_policy, policy_parameters

    args.think_slots = k
    actor, std_head, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=k, think_positions=min(k, 8) if k else None, static_kv=True)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=None,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    if (args.start + args.batches) * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")
    policy_parameters("latent", actor, decoder, train_encoder=True, train_decoder=True)
    groups = {"actor": [p for name in ACTOR_MODULES["latent"] for p in getattr(actor, name).parameters()],
              "encoder": [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()]}
    trained = [p for ps in groups.values() for p in ps]
    sizes = [sum(p.numel() for p in ps) for ps in groups.values()]
    per_block = args.batches // args.blocks
    blocks = torch.zeros(args.blocks, 2, sum(sizes), device=device)
    n = args.prompts * args.group
    start, done = time.perf_counter(), args.blocks
    for b in range(args.batches):
        if b % per_block == 0 and time.perf_counter() - start > args.seconds:
            done = b // per_block
            break
        index = args.start + b
        prompts = env.train.select(plan.indices[index * args.prompts:(index + 1) * args.prompts])
        lattice = env.answer_lattice(prompts, args.group, device)
        gen = torch.Generator(device=device).manual_seed(SEED_DOMAIN + (args.seed << 32) + index)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std_head, group=args.group, horizon=lattice.horizon, generator=gen)
            actions, _, _, valid = ro.actions()
            q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()
            coefficient = maxrl_coefficients(q, args.group).actor
        mu, std = latent_policy(actor, std_head, ro)
        answer, thought = split_objectives(P.log_prob(actions, mu, std) * valid, coefficient, k, n)
        for e, objective in enumerate((answer, thought)):
            if e and not k:
                break
            grads = torch.autograd.grad(objective, trained, retain_graph=e == 0, allow_unused=True)
            blocks[b // per_block, e] += torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                                     for p, g in zip(trained, grads)]) / per_block
    if done < 8:
        raise SystemExit(f"{label}: only {done} blocks inside --seconds")
    blocks = blocks[:done]
    stack = torch.stack([blocks.sum(1), blocks[:, 0], blocks[:, 1]], 1)
    result = {"schema": SCHEMA, "label": label, "path": path, "sha256": digest, "iteration": iteration, "think": k,
              "blocks": done, "batches_per_block": per_block, "seconds": time.perf_counter() - start, "groups": {}}
    offset = 0
    for name, size in zip(groups, sizes):
        dot, second = u_statistics(gram_matrix(stack[..., offset:offset + size]))
        offset += size
        noise = second.diagonal() - dot.diagonal()
        result["groups"][name] = {"summary": summary(dot, second, NAMES),
                                  "noise_share": (noise / noise[0]).tolist(),
                                  "signal_dot_all": (dot[0] / dot[0, 0]).tolist()}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", action="append", required=True, help="label=K=path, path being a checkpoint or 'parent'")
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan-prefix", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--batches", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=48)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--seconds", type=float, default=110, help="per cell: stop at the next block boundary past this")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    results = []
    for cell in args.cell:
        label, k, path = cell.split("=", 2)
        results.append(probe(args, pre, label, path, int(k), device))
        (args.out / "credit_split.json").write_text(json.dumps({"schema": SCHEMA, "results": results}, indent=2))
        print(label, results[-1]["blocks"], results[-1]["seconds"], json.dumps(results[-1]["groups"]["actor"]), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
