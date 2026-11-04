"""Paired MaxRL's gradient noise at fixed weights (CUDA; queue it through
mlq): does sharing a pair's answer noise make the J_{M-1} update quieter?

On unseen plan batches of the parent or a latent RL checkpoint, each
batch's prompts run twice from one seed: independent rows (``iid``) and
pairs sharing their answer noise (``crn``, ``TextEnv.rollout``'s
``answer_pairs``). The thought draws come first on the stream, so the two
runs think identically and differ only in the answer draws: the estimators
below are positively correlated, which sharpens their contrasts and leaves
each one's statistics valid (batches stay independent).

Estimators of the full trained gradient (actor, encoder, decoder and std
head), each in ``rl.py``'s sum convention:
- ``iid_level`` (the reference): independent rows, M = N / 2 blocks,
  MaxRL's level m_b on every action: the plain J_{M-1} control;
- ``crn``: shared answer noise, the partner as each thought's baseline
  (``maxrl.paired_maxrl_coefficients``);
- ``crn_level``: shared answer noise, m_b on the thoughts too (the pairing's
  sampler without its baseline);
- ``iid``: independent rows, the partner baseline (the baseline without the
  sampler);
- ``j15``: independent rows, MaxRL on all N rows (as trained, J_{N-1}: a
  different objective, compared by SNR and direction only).
Each also has its thought-score part alone (``<name>:think``).

The first four estimate one gradient, E g of J_{M-1}, so they differ only
in noise. The primary statistic is each one's noise power
V = E|g|^2 - |E g|^2 over ``iid_level``'s, with a delete-one-block
jackknife SE (``q_credit_probe``'s U-statistics on block means);
``bias`` is |E g_x - E g_ref|^2 / |E g_ref|^2 in SE units, a check that
the identity holds on the real policy.

Pre-registered reading (NOTES.md, "Pre-registration: paired MaxRL noise
probe", 2026-10-29; ``verdict``): ``crn`` is worth a training run against
``iid_level`` only if, at both checkpoints, its actor noise ratio is at most
0.8 with ratio + 2 SE < 1, it is significantly noisier on no parameter group,
and no J_{M-1} estimator shows a bias above 3 SE. ``j15``'s SNR is reported
beside it: a crn win over iid_level that loses to j15 does not argue for
replacing the J_{N-1} default. Fixed-weight noise is not learning."""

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
from .maxrl import maxrl_coefficients, paired_maxrl_coefficients
from .q_credit_probe import gram_matrix, summary, u_statistics
from .sft_onepass import make_plan
from .sigma_probe import load

SCHEMA = "paired_probe/v1"
SEED_DOMAIN = 7 << 60
REFERENCE = "iid_level"
J7 = ("iid_level", "crn", "crn_level", "iid")
TOTALS = J7 + ("j15",)
NAMES = TOTALS + tuple(f"{name}:think" for name in TOTALS)
NOISE_MAX, NOISE_SE, BIAS_SE = 0.8, 2.0, 3.0
REPLAY_TOLERANCE = 1e-3  # the replayed means against the rollout's, max abs coordinate (the gates'), fail closed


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
    ap.add_argument("--initial-std", type=float, default=0.1, help="the parent's")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batches % args.blocks or args.blocks < 3:
        ap.error("--batches must split into --blocks (3 or more) equal blocks")
    if args.group < 4 or args.group % 2:
        ap.error("--group pairs rows: even, 4 or more")
    return args


def coefficients(q_iid: torch.Tensor, q_crn: torch.Tensor, group: int) -> dict[str, tuple]:
    """Each total estimator's (thought, answer, decoder) row coefficients (B,), N times the
    sum convention's (``rl.paired_advantage``), and the run it reads."""
    out = {}
    for name, q, pairing in (("iid_level", q_iid, "iid_level"), ("crn", q_crn, "crn"),
                             ("crn_level", q_crn, "iid_level"), ("iid", q_iid, "iid")):
        co = paired_maxrl_coefficients(q, group, pairing)
        out[name] = ("crn" if name.startswith("crn") else "iid", co.thought, co.answer, co.decoder)
    full = maxrl_coefficients(q_iid, group)
    out["j15"] = ("iid", full.actor, full.actor, full.decoder)
    return {k: (run, *[(group * x).float() for x in v]) for k, (run, *v) in out.items()}


def contrasts(gram: torch.Tensor) -> dict:
    """From the (K, E, K, E) Gram matrix of block means: each J_{M-1} estimator's noise power
    over the reference's and its bias, and ``crn_mix``: the variance-optimal thought baseline
    lambda q_partner + (1 - lambda) m_b on the crn run (fit on the same blocks, so optimistic: a
    design input, not a verdict), each with a delete-one-block jackknife SE."""
    ref = NAMES.index(REFERENCE)

    def stats(g):
        dot, second = u_statistics(g)
        noise = second.diagonal() - dot.diagonal()
        out = {}
        for name in J7 + tuple(f"{n}:think" for n in J7):
            i, r = NAMES.index(name), NAMES.index(REFERENCE if ":" not in name else f"{REFERENCE}:think")
            diff = dot[i, i] + dot[r, r] - 2 * dot[i, r]
            out[name] = {"noise_ratio": float(noise[i] / noise[r]), "bias": float(diff / dot[r, r]),
                         "bias_sq_norm": float(diff)}
        # The thought baseline lambda q_partner + (1 - lambda) m_b on the crn run: its update is
        # crn_level + lambda (crn - crn_level), with noise V_l + 2 lambda C + lambda^2 D.
        cov = second - dot
        p, l, r = NAMES.index("crn"), NAMES.index("crn_level"), NAMES.index(REFERENCE)
        d = cov[p, p] + cov[l, l] - 2 * cov[p, l]
        c = cov[p, l] - cov[l, l]
        lam = -c / d
        out["crn_mix"] = {"lambda": float(lam), "noise_ratio": float((cov[l, l] + 2 * lam * c + lam ** 2 * d) / noise[r])}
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
        if "bias" in entry:
            # The raw |E g_x - E g_ref|^2 in its own SE units: no division by a |E g_ref|^2 that may not resolve.
            se = entry["bias_sq_norm_se"]
            entry["bias_z"] = entry["bias_sq_norm"] / se if se > 0 else math.nan
    assert ref == 0  # summary's cos_ref / ascent_ref read the first name
    return point


def verdict(results: list[dict]) -> dict:
    """The pre-registered reading, per parameter group: the optimizers normalize each group's
    step, so a group's own noise decides its update, not its share of the summed noise. At every
    checkpoint, ``crn`` must be quieter on the actor (whose thought credit the partner baseline
    targets), ratio <= NOISE_MAX and ratio + NOISE_SE SE < 1, and significantly noisier on no group
    (ratio - NOISE_SE SE > 1); no J_{M-1} estimator may show a bias z above BIAS_SE on any group,
    and an unresolved (NaN) bias counts as failing."""
    quieter, noisier, biased = True, [], []
    for r in results:
        actor = r["contrast"]["actor"]["crn"]
        quieter &= actor["noise_ratio"] <= NOISE_MAX and actor["noise_ratio"] + NOISE_SE * actor["noise_ratio_se"] < 1
        for group, contrast in r["contrast"].items():
            c = contrast["crn"]
            if c["noise_ratio"] - NOISE_SE * c["noise_ratio_se"] > 1:
                noisier.append((r["checkpoint"], group, c["noise_ratio"]))
            biased += [(r["checkpoint"], group, name) for name in J7[1:]
                       if not contrast[name]["bias_z"] <= BIAS_SE]
    return {"crn_quieter_actor": bool(quieter), "crn_noisier": noisier, "biased": biased,
            "train_crn_vs_iid_level": bool(quieter) and not noisier and not biased}


def probe(args, checkpoint: str, device) -> dict:
    from .rl import ACTOR_MODULES, ENCODER_MODULES, latent_policy, policy_parameters

    ns = argparse.Namespace(**{**vars(args), "checkpoint": checkpoint})
    pre, actor, std_head, decoder, slots, digest, iteration = load(ns, device)
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots, static_kv=True)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=None,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    if (args.start + args.batches) * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")
    params, extra = policy_parameters("latent", actor, decoder, train_encoder=True, train_decoder=True)
    std_params = list(std_head.parameters())
    for p in std_params:
        p.requires_grad_(True)
    own = [p for name in ACTOR_MODULES["latent"] for p in getattr(actor, name).parameters()]
    groups = {"actor": own, "encoder": [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()],
              "decoder": extra["decoder"], "std": std_params}
    trained = [p for ps in groups.values() for p in ps]
    assert len({id(p) for p in trained}) == len(trained) == len(params) + len(std_params)
    sizes = [sum(p.numel() for p in ps) for ps in groups.values()]
    per_block = args.batches // args.blocks
    blocks = torch.zeros(args.blocks, len(NAMES), sum(sizes), device=device)
    group, n = args.group, args.prompts * args.group
    replay_gap, replay_relative, q_means, gaps, start = 0.0, 0.0, {"iid": [], "crn": []}, [], time.perf_counter()
    for b in range(args.batches):
        index = args.start + b
        prompts = env.train.select(plan.indices[index * args.prompts:(index + 1) * args.prompts])
        lattice = env.answer_lattice(prompts, group, device)
        runs, q = {}, {}
        for run in ("iid", "crn"):
            gen = torch.Generator(device=device).manual_seed(SEED_DOMAIN + (args.seed << 32) + index)
            with torch.no_grad():
                runs[run] = env.rollout(actor, decoder, prompts, std=std_head, generator=gen, group=group,
                                        horizon=lattice.horizon, answer_pairs=run == "crn")
                q[run] = expected_exact_match(decoder(runs[run].latents).float().log_softmax(-1), runs[run].valid,
                                              lattice).double()
            q_means[run].append(float(q[run].mean()))
        gaps.append(float((q["crn"].view(-1, 2)[:, 0] - q["crn"].view(-1, 2)[:, 1]).abs().mean()))
        co = coefficients(q["iid"], q["crn"], group)
        for run, ro in runs.items():
            # One run's replay graph at a time: its estimators' gradients, then it is freed.
            actions, means, _, valid = ro.actions()
            mu, std = latent_policy(actor, std_head, ro)
            gap = (mu.detach() - means)[valid]
            replay_gap = max(replay_gap, float(gap.abs().max()))
            # The same gap in noise units, ||mu - mean|| / ||sigma||: how far a score moves.
            replay_relative = max(replay_relative, float((gap.norm(dim=-1) / std.detach()[valid].norm(dim=-1)).max()))
            logp = P.log_prob(actions, mu, std) * valid
            k = ro.think
            think_sum, answer_sum = logp[:, :k].sum(-1), logp[:, k:].sum(-1)
            decoded = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
            surrogates = []
            for name in TOTALS:
                reads, thought, answer, dec = co[name]
                if reads == run:
                    surrogates.append((name, (thought * think_sum + answer * answer_sum + dec * decoded).sum() / n))
                    surrogates.append((f"{name}:think", (thought * think_sum).sum() / n))
            for j, (name, objective) in enumerate(surrogates):
                grads = torch.autograd.grad(objective, trained, retain_graph=j < len(surrogates) - 1,
                                            allow_unused=True)
                flat = torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(trained, grads)])
                blocks[b // per_block, NAMES.index(name)] += flat / per_block
            del mu, std, logp, think_sum, answer_sum, decoded, surrogates
    seconds = time.perf_counter() - start
    if not replay_gap <= REPLAY_TOLERANCE:
        raise SystemExit(f"the replay drifted from the rollout ({replay_gap:.2e}): the scores are not the draws'")
    bounds = np.cumsum([0] + sizes)
    grams = {name: gram_matrix(blocks[..., lo:hi]).cpu() for name, lo, hi in zip(groups, bounds[:-1], bounds[1:])}
    grams["all"] = sum(grams.values())
    del blocks
    result = {"checkpoint": checkpoint, "checkpoint_sha256": digest, "iteration": iteration, "think_slots": slots,
              "parameters": dict(zip(groups, sizes)), "seconds": seconds, "replay_max_abs_gap": replay_gap,
              "replay_max_relative_gap": replay_relative,
              "reward": {run: float(np.mean(v)) for run, v in q_means.items()},
              "crn_within_pair_q_gap": float(np.mean(gaps)), "summary": {}, "contrast": {}}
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
        # Each checkpoint's result as it completes: a later failure keeps the earlier ones.
        (args.out / f"checkpoint_{i}.json").write_text(json.dumps(results[-1], indent=2))
        torch.cuda.empty_cache()
    out = {"schema": SCHEMA, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "plan_batches": [args.start, args.start + args.batches], "results": results, "verdict": verdict(results)}
    (args.out / "paired_probe.json").write_text(json.dumps(out, indent=2))
    for r in results:
        c = r["contrast"]["all"]
        print(r["checkpoint"], {name: (round(c[name]["noise_ratio"], 3), round(c[name]["noise_ratio_se"], 3),
                                       round(c[name]["bias_z"], 2)) for name in J7[1:]},
              {name: round(r["summary"]["all"][name]["snr_batch"], 4) for name in TOTALS},
              {k: round(v, 3) for k, v in c["crn_mix"].items()}, round(r["seconds"]))
    print(json.dumps(out["verdict"]))


if __name__ == "__main__":
    main()
