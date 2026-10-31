"""Counterfactual thought baseline's gradient noise at fixed weights (CUDA; queue it through mlq).

The paired probe (NOTES.md, its result, 2026-10-29) measured that a partner sharing a row's answer
noise cuts the thought part's noise to 0.24-0.34, and that scoring both coupled rows costs that gain
back on the answer side. Here no scored row is coupled. Each plan batch runs:
- the policy's independent rows, as trained: thoughts z_i, answer noise eps_i, q_i = q(z_i, eps_i);
- one no-grad rerun from the same seed with every row's thoughts replaced by the next row's
  (``maxrl.cross_rows``), giving b_i = q(z_{i+1}, eps_i). Thought draws are forced, not fed, so the
  stream, and hence every eps_i, is the first run's: checked exactly, fail closed.

Estimators of the full trained gradient (actor, encoder, decoder and std head), sum convention:
- ``maxrl`` (the reference): J_{N-1} with MaxRL's level on every action;
- ``crossed``: the same objective and scored rows, b_i as the thought baseline
  (``maxrl.crossed_maxrl_coefficients``); its answer and decoder terms are the reference's.
Each also has its thought-score part alone (``<name>:think``).

Pre-registered reading: NOTES.md, "Pre-registration: counterfactual thought baseline", 2026-10-30;
``verdict``. Fixed-weight noise is not learning."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .env import TextEnv
from .marginal import expected_exact_match
from .maxrl import cross_rows, crossed_maxrl_coefficients
from .q_credit_probe import gram_matrix, summary, u_statistics
from .sft_onepass import make_plan
from .sigma_probe import load
from .step_walk import StepWalk, walk_report

SCHEMA = "crossed_probe/v1"
SEED_DOMAIN = 8 << 60
TOTALS = ("maxrl", "crossed")
NAMES = TOTALS + tuple(f"{name}:think" for name in TOTALS) + ("answer",)
WALKS = ("maxrl", "crossed", "answer")
KL_BATCHES = 4
NOISE_MAX, NOISE_BOUND, NOISE_SE, BIAS_SE = 0.65, 0.8, 2.0, 3.0
REPLAY_TOLERANCE = 1e-3  # the gates': replayed means against the rollout's, max abs coordinate


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, nargs="+", help="latent RL latest.pt files, or 'parent'")
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan-prefix", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--start", type=int, required=True, help="the first plan batch (unseen by every run and gate)")
    ap.add_argument("--batches", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=8, help="the parent's (RL checkpoints carry theirs)")
    ap.add_argument("--think-positions", type=int, help="positions the thoughts share")
    ap.add_argument("--walk-lr", type=float, help="walk NorMuon at this lr over the first half of the batches, scored on the second")
    ap.add_argument("--initial-std", type=float, default=0.1, help="the parent's")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batches % args.blocks or args.blocks < 3:
        ap.error("--batches must split into --blocks (3 or more) equal blocks")
    if args.group < 2:
        ap.error("--group: 2 or more rows")
    return args


def coefficients(q: torch.Tensor, baseline: torch.Tensor, group: int) -> dict[str, tuple]:
    """Each estimator's (thought, answer, decoder) coefficients (B,), N times the sum convention's."""
    co = crossed_maxrl_coefficients(q, baseline, group)
    return {"maxrl": tuple((group * x).float() for x in (co.answer, co.answer, co.decoder)),
            "crossed": tuple((group * x).float() for x in (co.thought, co.answer, co.decoder))}


def contrasts(gram: torch.Tensor) -> dict:
    """From the (K, E, K, E) Gram matrix of block means: ``crossed``'s noise power over the
    reference's, whole and thought part, its bias, and ``mix``: the variance-optimal
    lambda b_i + (1 - lambda) m_i (fit on the same blocks, so optimistic: a design input), each
    with a delete-one-block jackknife SE."""
    def stats(g):
        dot, second = u_statistics(g)
        cov = second - dot
        out = {}
        for name, ref in (("crossed", "maxrl"), ("crossed:think", "maxrl:think")):
            i, r = NAMES.index(name), NAMES.index(ref)
            diff = dot[i, i] + dot[r, r] - 2 * dot[i, r]
            out[name] = {"noise_ratio": float(cov[i, i] / cov[r, r]), "bias_sq_norm": float(diff)}
        i, r = NAMES.index("crossed"), NAMES.index("maxrl")
        d = cov[i, i] + cov[r, r] - 2 * cov[i, r]
        c = cov[i, r] - cov[r, r]
        lam = -c / d
        out["mix"] = {"lambda": float(lam), "noise_ratio": float((cov[r, r] + 2 * lam * c + lam ** 2 * d) / cov[r, r])}
        return out

    k = gram.shape[0]
    point = stats(gram)
    keep = torch.ones(k, dtype=torch.bool)
    reps = []
    for j in range(k):
        keep[j] = False
        reps.append(stats(gram[keep][:, :, keep]))
        keep[j] = True
    for name, entry in point.items():
        for stat in list(entry):
            values = np.array([rep[name][stat] for rep in reps])
            entry[f"{stat}_se"] = float(np.sqrt((k - 1) / k * ((values - values.mean()) ** 2).sum()))
        if "bias_sq_norm" in entry:
            # An exactly equal group (the decoder's, by construction) resolves to no bias, not 0 / 0.
            se = entry["bias_sq_norm_se"]
            entry["bias_z"] = entry["bias_sq_norm"] / se if se > 0 else (0.0 if entry["bias_sq_norm"] == 0 else math.nan)
    return point


def verdict(results: list[dict]) -> dict:
    """The pre-registered reading, per parameter group at every checkpoint: the actor's noise
    ratio <= NOISE_MAX with ratio + NOISE_SE SE < NOISE_BOUND; no group significantly noisier; no
    bias z above BIAS_SE on any group, a NaN bias failing."""
    quieter, noisier, biased = True, [], []
    for r in results:
        actor = r["contrast"]["actor"]["crossed"]
        quieter &= actor["noise_ratio"] <= NOISE_MAX and actor["noise_ratio"] + NOISE_SE * actor["noise_ratio_se"] < NOISE_BOUND
        for group, contrast in r["contrast"].items():
            c = contrast["crossed"]
            if not c["noise_ratio"] - NOISE_SE * c["noise_ratio_se"] <= 1:
                noisier.append((r["checkpoint"], group, c["noise_ratio"]))
            if not c["bias_z"] <= BIAS_SE:
                biased.append((r["checkpoint"], group, c["bias_z"]))
    return {"crossed_quieter_actor": bool(quieter), "crossed_noisier": noisier, "biased": biased,
            "train_crossed_vs_maxrl": bool(quieter) and not noisier and not biased}


@torch.no_grad()
def step_kl(args, env, plan, actor, std_head, decoder, walk: StepWalk, device) -> dict:
    """Mean per-action KL of the policy at the walk's end from its start, on held rows."""
    from .rl import latent_policy

    total = {"think": 0.0, "answer": 0.0}
    kept = [p.detach().clone() for p in walk.start]
    for b in range(KL_BATCHES):
        index = args.start + args.batches + b
        prompts = env.train.select(plan.indices[index * args.prompts:(index + 1) * args.prompts])
        ro = env.rollout(actor, decoder, prompts, std=std_head, group=args.group,
                         generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN + (args.seed << 32) + index))
        valid, k = ro.actions()[3], ro.think
        mu0, std0 = latent_policy(actor, std_head, ro)
        for p, s in zip(walk.start, walk.shadow):
            p.copy_(s)
        mu1, std1 = latent_policy(actor, std_head, ro)
        for p, c in zip(walk.start, kept):
            p.copy_(c)
        mean, scale = P.kl(mu0, std0, mu1, std1)
        kl = mean + scale
        total["think"] += float(kl[:, :k].mean()) / KL_BATCHES
        total["answer"] += float(kl[:, k:][valid[:, k:]].mean()) / KL_BATCHES
    return total


def probe(args, checkpoint: str, device) -> dict:
    from .rl import ACTOR_MODULES, ENCODER_MODULES, latent_policy, policy_parameters

    ns = argparse.Namespace(**{**vars(args), "checkpoint": checkpoint})
    pre, actor, std_head, decoder, slots, digest, iteration = load(ns, device)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots, think_positions=args.think_positions, static_kv=True)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=None,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    if (args.start + args.batches) * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")
    params, extra = policy_parameters("latent", actor, decoder, train_encoder=True, train_decoder=True)
    std_params = list(std_head.parameters())
    for p in std_params:
        p.requires_grad_(True)
    own = [p for name in ACTOR_MODULES["latent"] for p in getattr(actor, name).parameters()]
    # The actor's parts, each with its own moments; "actor" is their sum.
    parts = {"predictor_in": list(actor.predictor_in.parameters()), "mu_proj": list(actor.mu_proj.parameters()),
             **{f"L{i}": list(b.parameters()) for i, b in enumerate(actor.predictor.blocks)}}
    parts["pos_norm"] = [actor.predictor.pos, *actor.predictor.norm.parameters()]
    assert sum(map(len, parts.values())) == len(own)
    groups = {**parts, "encoder": [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()],
              "decoder": extra["decoder"], "std": std_params}
    trained = [p for ps in groups.values() for p in ps]
    assert len({id(p) for p in trained}) == len(trained) == len(params) + len(std_params)
    sizes = [sum(p.numel() for p in ps) for ps in groups.values()]
    per_block = args.batches // args.blocks
    blocks = torch.zeros(args.blocks, len(NAMES), sum(sizes), device=device)
    walks, walk_index, walk_slices, walk_modules = {}, [], [], {}
    if args.walk_lr is not None:
        from .optim import split_parameters
        from .rl import WEIGHT_DECAY
        matrices, splits, _ = split_parameters(actor, actor.interface_layers())
        place, at = {}, 0
        for p in trained:
            place[id(p)] = (len(place), slice(at, at + p.numel()))
            at += p.numel()
        matrices = [p for p in matrices if id(p) in {id(q) for q in own}]
        walk_index = [place[id(p)][0] for p in matrices]
        walk_slices = [place[id(p)][1] for p in matrices]
        for name, ps in parts.items():
            members = [i for i, p in enumerate(matrices) if any(p is q for q in ps)]
            if members:
                walk_modules[name] = members
        walk_modules["actor"] = list(range(len(matrices)))
        walks = {name: StepWalk(matrices, splits, args.walk_lr, WEIGHT_DECAY) for name in WALKS}
    group, n = args.group, args.prompts * args.group
    replay_gap, rewards, cross_rewards, gaps, level_gaps = 0.0, [], [], [], []
    rollout_seconds, cross_seconds, start = 0.0, 0.0, time.perf_counter()
    for b in range(args.batches):
        index = args.start + b
        prompts = env.train.select(plan.indices[index * args.prompts:(index + 1) * args.prompts])
        lattice = env.answer_lattice(prompts, group, device)
        seed = SEED_DOMAIN + (args.seed << 32) + index
        with torch.no_grad():
            torch.cuda.synchronize()  # the previous batch's backward work is not this rollout's
            t0 = time.perf_counter()
            ro = env.rollout(actor, decoder, prompts, std=std_head, group=group, horizon=lattice.horizon,
                             generator=torch.Generator(device=device).manual_seed(seed))
            actions, means, noise, valid = ro.actions()
            q = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            k = ro.think
            crossed = cross_rows(actions[:, :k], group)
            cf = env.rollout(actor, decoder, prompts, std=std_head, group=group, horizon=lattice.horizon,
                             generator=torch.Generator(device=device).manual_seed(seed),
                             think_forced=crossed, think_override=torch.ones(k, dtype=torch.bool, device=device))
            baseline = expected_exact_match(decoder(cf.latents).float().log_softmax(-1), cf.valid, lattice).double()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
        rollout_seconds += t1 - t0
        cross_seconds += t2 - t1
        cf_actions, _, cf_noise, cf_valid = cf.actions()
        if not (torch.equal(cf_noise[:, k:], noise[:, k:]) and torch.equal(cf_valid, valid)
                and torch.equal(cf_actions[:, :k], crossed)):
            raise SystemExit("the crossed run is not the first run's answer noise after the next row's thoughts")
        if b % per_block == 0:  # the rerun's graph-replayed means against a fresh replay, as for the first run
            with torch.no_grad():
                cf_replay = float((latent_policy(actor, std_head, cf)[0] - cf.actions()[1])[cf_valid].abs().max())
            replay_gap = max(replay_gap, cf_replay)
        co = coefficients(q, baseline, group)
        rewards.append(float(q.mean()))
        cross_rewards.append(float(baseline.mean()))
        gaps.append(float((q - baseline).pow(2).mean()))
        level_gaps.append(float((q.view(-1, group) - q.view(-1, group).mean(1, keepdim=True)).pow(2).sum()
                                / (q.numel() - q.numel() / group)))
        mu, std = latent_policy(actor, std_head, ro)
        replay_gap = max(replay_gap, float((mu.detach() - means)[valid].abs().max()))
        logp = P.log_prob(actions, mu, std) * valid
        think_sum, answer_sum = logp[:, :k].sum(-1), logp[:, k:].sum(-1)
        decoded = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
        surrogates = []
        for name in TOTALS:
            thought, answer, dec = co[name]
            surrogates.append((name, (thought * think_sum + answer * answer_sum + dec * decoded).sum() / n))
            surrogates.append((f"{name}:think", (thought * think_sum).sum() / n))
        surrogates.append(("answer", (co["maxrl"][1] * answer_sum + co["maxrl"][2] * decoded).sum() / n))
        for j, (name, objective) in enumerate(surrogates):
            grads = torch.autograd.grad(objective, trained, retain_graph=j < len(surrogates) - 1, allow_unused=True)
            flat = torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(trained, grads)])
            blocks[b // per_block, NAMES.index(name)] += flat / per_block
            if name in walks and b < args.batches // 2:
                walks[name].ascend([(torch.zeros_like(trained[i]) if grads[i] is None else grads[i]) for i in walk_index])
        del mu, std, logp, think_sum, answer_sum, decoded, surrogates
    seconds = time.perf_counter() - start
    if not replay_gap <= REPLAY_TOLERANCE:
        raise SystemExit(f"the replay drifted from the rollout ({replay_gap:.2e}): the scores are not the draws'")
    bounds = np.cumsum([0] + sizes)
    grams = {name: gram_matrix(blocks[..., lo:hi]).cpu() for name, lo, hi in zip(groups, bounds[:-1], bounds[1:])}
    grams["all"] = sum(grams.values())
    grams["actor"] = sum(grams[name] for name in parts)
    walk = {}
    if walks:
        held = blocks[args.blocks // 2:]
        for name, w in walks.items():
            delta = w.displacement()
            walk[name] = {"against": {ref: walk_report(delta, walk_modules, held[:, NAMES.index(ref)], walk_slices, args.walk_lr, w.steps)
                                      for ref in WALKS},
                          "kl": step_kl(args, env, plan, actor, std_head, decoder, w, device)}
    del blocks
    result = {"checkpoint": checkpoint, "checkpoint_sha256": digest, "iteration": iteration, "think_slots": slots,
              "parameters": dict(zip(groups, sizes)), "seconds": seconds, "replay_max_abs_gap": replay_gap,
              "rollout_seconds": rollout_seconds, "cross_rollout_seconds": cross_seconds,
              "reward": float(np.mean(rewards)), "crossed_reward": float(np.mean(cross_rewards)),
              "q_minus_baseline_sq": float(np.mean(gaps)), "within_group_q_var": float(np.mean(level_gaps)),
              "walk": walk, "summary": {}, "contrast": {}}
    for name, gram in grams.items():
        result["summary"][name] = summary(*u_statistics(gram), NAMES)
        for entry in result["summary"][name].values():
            entry["snr_batch"] = entry["snr"] / per_block
        result["contrast"][name] = contrasts(gram)
    return result


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for i, checkpoint in enumerate(args.checkpoint):
        results.append(probe(args, checkpoint, device))
        (args.out / f"checkpoint_{i}.json").write_text(json.dumps(results[-1], indent=2))
        torch.cuda.empty_cache()
    out = {"schema": SCHEMA, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "plan_batches": [args.start, args.start + args.batches], "results": results, "verdict": verdict(results)}
    (args.out / "crossed_probe.json").write_text(json.dumps(out, indent=2))
    for r in results:
        c = r["contrast"]
        print(r["checkpoint"], {g: (round(c[g]["crossed"]["noise_ratio"], 3), round(c[g]["crossed"]["noise_ratio_se"], 3),
                                    round(c[g]["crossed:think"]["noise_ratio"], 3)) for g in c},
              round(r["rollout_seconds"]), round(r["cross_rollout_seconds"]), round(r["seconds"]))
    print(json.dumps(out["verdict"]))


if __name__ == "__main__":
    main()
