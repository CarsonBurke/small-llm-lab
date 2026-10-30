"""The thought std head's gradient signal at fixed weights (CUDA; queue it
through mlq): is there a coherent sigma direction for a parameterization to
follow, and does its estimator hide it?

On unseen plan batches of a latent RL checkpoint (or the parent with
``--initial-std``), MaxRL's gradient of J with respect to the std head
(``policy.ThoughtStd``: the bias, the state-independent log-scale, and the
weight, its state dependence), by two estimators of the same expectation:

- ``score`` (as trained): sum_t N a_i grad log pi(z_t), the row's actor
  coefficient N a_i (``maxrl_coefficients``) on each action's score;
- ``pathwise``: sum_t N c_i (d_t / sigma_t) . eps_t grad sigma_t, with
  N c_i = N dJ / dq_i (the decoder's coefficient) and d = dq / d eps the
  exact causal derivative (``action_derivatives``; dq / dz_t = d_t / sigma_t
  with the later noise held). E[score] = E[pathwise] (Stein's lemma per
  action, each row's coefficient free of its own noise).

Block means of the batches' gradients give each estimator's |E g|^2
(unbiased U-statistic), its share of the one-batch second moment (snr) and
the cosine between the two means (``cos_ref``, about 1 when both are
right and the signal resolves), each with a jackknife SE; per parameter
part (bias, weight) too. ``direction`` is the bias gradient's mean
coordinate in SE units (positive: J rises with a larger sigma)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from . import policy as P
from .action_derivatives import action_derivatives, check_replay
from .env import TextEnv, load_pretrained
from .gate import load_grader
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .q_credit_probe import gram_matrix, jackknife
from .runs import load_parent
from .sft_onepass import make_plan

SCHEMA = "sigma_probe/v1"
SEED_DOMAIN = 5 << 60
ESTIMATORS = ("score", "pathwise")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="a latent RL latest.pt, or 'parent'")
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan-prefix", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--start", type=int, required=True, help="the first plan batch (unseen by every run compared)")
    ap.add_argument("--batches", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=8, help="the parent's (RL checkpoints carry theirs)")
    ap.add_argument("--initial-std", type=float, default=0.1, help="the parent's")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batches % args.blocks or args.blocks < 3:
        ap.error("--batches must split into --blocks (3 or more) equal blocks")
    return args


def load(args, device):
    pre = load_pretrained(args.pretrain, device, arm="latent")
    actor = copy.deepcopy(pre.model).eval().requires_grad_(False)
    decoder, _ = load_grader(None, actor, device)
    if args.checkpoint == "parent":
        std = P.ThoughtStd(actor.cfg.dim, actor.cfg.latent_dim, args.initial_std).to(device)
        return pre, actor, std, decoder, args.think_slots, "parent", 0
    state, digest = load_parent(Path(args.checkpoint))
    contract = state["contract"]
    if contract["stage"] != "rl" or contract["arm"] != "latent" or contract["parents"]["pretrain"] != pre.digest:
        raise SystemExit("not a latent RL checkpoint of --pretrain")
    if contract["prompt_plan"]["seed"] != args.plan_seed:
        raise SystemExit("--plan-seed differs from the run's")
    actor.load_state_dict(state["actor"])
    std = P.ThoughtStd(actor.cfg.dim, actor.cfg.latent_dim, contract["policy"]["initial_std"]).to(device)
    std.load_state_dict(state["thought_std"])
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    return pre, actor, std, decoder.eval().requires_grad_(False), contract.get("think", {"slots": 0})["slots"], digest, int(state["iter"])


def surrogates(std_head, ro, d, a, c, valid, latent_policy, actor):
    """(score, pathwise) objectives whose std-head gradients are the two
    estimators of grad J; rows weighted N a_i and N c_i (B,)."""
    actions, _, eps, _ = ro.actions()
    mu, std = latent_policy(actor, std_head, ro)
    mu = mu.detach()
    score = ((a[:, None] * P.log_prob(actions, mu, std)) * valid).sum(-1).mean()
    pathwise = ((c[:, None, None] * (d / std.detach()) * eps.float() * std).sum(-1) * valid).sum(-1).mean()
    return score, pathwise


def summarize(blocks: torch.Tensor, per_block: int) -> dict:
    """``q_credit_probe.jackknife`` of (blocks, E, P) block means of
    ``per_block`` batches each, with the one-batch snr (a block mean's noise
    power is 1 / per_block one batch's)."""
    out = jackknife(gram_matrix(blocks).cpu(), ESTIMATORS)
    for name in ESTIMATORS:
        out[name]["snr_batch"] = out[name]["snr"] / per_block
        out[name]["snr_batch_se"] = out[name]["snr_se"] / per_block
    return out


def main(argv=None):
    from .rl import latent_policy

    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre, actor, std_head, decoder, slots, digest, iteration = load(args, device)
    std_head.eval().requires_grad_(True)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=None,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    if (args.start + args.batches) * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")
    params = [std_head.head.bias, std_head.head.weight]
    sizes = [p.numel() for p in params]
    per_block = args.batches // args.blocks
    blocks = torch.zeros(args.blocks, len(ESTIMATORS), sum(sizes), device=device, dtype=torch.float64)
    checks, sigma, reward = [], [], []
    start = time.perf_counter()
    for b in range(args.batches):
        batch = args.start + b
        prompts = env.train.select(plan.indices[batch * args.prompts:(batch + 1) * args.prompts])
        gen = torch.Generator(device=device).manual_seed(SEED_DOMAIN + (args.seed << 32) + batch)
        lattice = env.answer_lattice(prompts, args.group, device)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std_head, generator=gen, group=args.group,
                             horizon=lattice.horizon)
            # The training reward: the decoder's E[R | z] over its token draws, exactly (rl.collect).
            success = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
            ro.rewards = success.float()
        d, check = action_derivatives(actor, std_head, decoder, ro, lattice)
        check_replay(check, f"plan batch {batch}")
        checks.append(check)
        mx = maxrl_coefficients(success, args.group)
        a, c = (args.group * mx.actor).float(), (args.group * mx.decoder).float()
        valid = ro.actions()[3]
        for e, objective in enumerate(surrogates(std_head, ro, d, a, c, valid, latent_policy, actor)):
            grads = torch.autograd.grad(objective, params, retain_graph=e + 1 < len(ESTIMATORS))
            blocks[b // per_block, e] += torch.cat([g.flatten() for g in grads]).double() / per_block
        with torch.no_grad():
            sigma.append(float(latent_policy(actor, std_head, ro)[1].mean()))
            reward.append(float(ro.rewards.mean()))
        print(f"sigma probe batch {b + 1}/{args.batches}", flush=True)
    bias = slice(0, sizes[0])
    result = {"schema": SCHEMA, "checkpoint": args.checkpoint, "checkpoint_sha256": digest, "iteration": iteration,
              "plan_batches": [args.start, args.start + args.batches], "blocks": args.blocks, "seed_domain": SEED_DOMAIN,
              "seed": args.seed, "sigma_mean": sum(sigma) / len(sigma),
              "expected_reward_mean": sum(reward) / len(reward),
              "replay_worst": {k: max(c[k] for c in checks) for k in checks[0]},
              "all": summarize(blocks, per_block), "bias": summarize(blocks[..., bias].contiguous(), per_block),
              "weight": summarize(blocks[..., sizes[0]:].contiguous(), per_block)}
    # The bias gradient's mean coordinate across blocks, in SE units, per estimator.
    mean_bias = blocks[..., bias].mean(-1)  # (blocks, E)
    result["direction"] = {name: float(mean_bias[:, e].mean() / (mean_bias[:, e].std() / args.blocks ** 0.5))
                           for e, name in enumerate(ESTIMATORS)}
    result["seconds"] = time.perf_counter() - start
    (args.out / "sigma_probe.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("sigma_mean", "direction", "replay_worst")}), flush=True)
    for part in ("all", "bias", "weight"):
        print(part, json.dumps({n: {k: round(v, 5) for k, v in result[part][n].items()} for n in ESTIMATORS}),
              flush=True)


if __name__ == "__main__":
    main()
