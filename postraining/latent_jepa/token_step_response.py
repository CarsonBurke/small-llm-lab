"""Frozen-parent step response of the token arm's score update
(docs/latent_jepa/latent_jepa_token_rl_bottleneck_protocol_20261027.md). Nothing is trained.

Reward is exact match of the decoded answer, so a prompt's expected reward at
temperature t is the probability of its gold completion (the answer's ids,
then ``</answer>``). ``gold_logp`` teacher-forces that completion through
``token_logits``, the layout every rollout replays. Under the byte vocabulary
it is the only completion that decodes to the gold string; under BPE it is a
lower bound, whose gap to sampled reward is measured at the parent. So
J_t(theta) = mean_p p_t(gold_p) is deterministic. Its autograd gradient is
the exact policy gradient. The group-mean score update (``token_terms``,
minimized) has expectation -((G - 1) / G) * grad J_t on its batch's prompts.

Per temperature, on the plan's first ``--batches`` batches (the prompts and
rollout seeds of the one-pass runs' first iterations):

- the estimator check: the score gradients against the exact gradient on the
  same prompts (cosine, projection ratio, exact one-batch noise and SNR, the
  cosine that SNR predicts for the mean);
- the step response: Adam-normalized directions (mean gradient over a pool
  of batches / (sqrt(v) + eps), v the mean squared gradient over all
  batches) for pools of 1, 4, 16 and all batches, the exact gradient, and
  the gold-answer SFT gradient, each scaled to every ``--kls`` per-action KL
  on its pool's last batch (as the trust region measures it). The scaled
  step is evaluated on ``--eval-prompts`` held-out train-pool prompts
  outside the plan, paired against the parent: change in J at every
  temperature, greedy accuracy and the fraction of greedy decisions changed.

Neither dev nor sealed is touched. Results go to ``summary.json``,
``metrics.jsonl`` and the run's ``tensorboard/``.

    python -m postraining.latent_jepa.token_step_response --run-dir ... --pretrain .../token/final.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import TextEnv, load_pretrained
from .rl import ACTOR_MODULES, token_logits, token_terms
from .runs import Run
from .sft_onepass import make_plan
from .text import EpisodeRollout, Episodes, _left_pad

# (batches per pool, replicates): disjoint consecutive pools from the start of the plan.
POOLS = ((1, 8), (4, 8), (16, 4))
SFT_POOL = 16
EPS = 1e-8


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True, help="the token arm's pretraining checkpoint")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--kls", type=float, nargs="+", default=[0.02, 0.005, 0.00125, 0.0003125])
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--eval-prompts", type=int, default=4096)
    ap.add_argument("--samples", type=int, default=4, help="sampled completions per evaluation prompt at the parent")
    ap.add_argument("--chunk", type=int, default=1024, help="rows per evaluation forward")
    ap.add_argument("--plan-size", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.batches < max(size * reps for size, reps in POOLS) or args.batches < SFT_POOL:
        ap.error(f"--batches must cover the pools {POOLS}")
    if min(args.temperatures) <= 0:
        ap.error("temperatures are positive (greedy is evaluated separately)")
    return args


def gold_rollout(env: TextEnv, prompts: Episodes, device) -> EpisodeRollout:
    """Each prompt's gold completion as a rollout: prompts left-padded as a
    rollout pads them, the answer's ids then ``</answer>``, right-padded."""
    rows = [prompts.prompt(i, env.corpus.slots) for i in range(len(prompts))]
    gold = env.gold_tokens(prompts)
    prompt_tokens, prompt_valid, _ = _left_pad(rows, env.vocab.pad, device)
    width = max(map(len, gold))
    tokens = torch.full((len(rows), width), env.vocab.pad, dtype=torch.long)
    valid = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, g in enumerate(gold):
        tokens[i, : len(g)] = torch.tensor(g)
        valid[i, : len(g)] = True
    empty = torch.zeros(len(rows), width, 0, device=device)
    return EpisodeRollout(rows, prompt_tokens, prompt_valid, torch.zeros(len(rows), prompt_tokens.shape[1], 0, device=device),
                          empty, empty, empty, tokens.to(device), valid.to(device), list(prompts.answers),
                          torch.ones(len(rows), device=device), 1)


def gold_logp(lm, ro: EpisodeRollout, temperatures) -> torch.Tensor:
    """(len(temperatures), B) log-probability of each row's completion at each
    temperature, from one forward."""
    logits = token_logits(lm, ro, 1.0)
    out = []
    for t in temperatures:
        logp = (logits / t).log_softmax(-1).gather(-1, ro.tokens[..., None])[..., 0]
        out.append((logp * ro.valid).sum(-1))
    return torch.stack(out)


class Params:
    """The actor's trainable parameters as one flat vector."""

    def __init__(self, params: list[torch.Tensor]):
        self.params = params
        self.origin = self.get()

    def get(self) -> torch.Tensor:
        return torch.cat([p.detach().flatten() for p in self.params])

    @torch.no_grad()
    def set(self, flat: torch.Tensor):
        i = 0
        for p in self.params:
            p.copy_(flat[i : i + p.numel()].view_as(p))
            i += p.numel()

    def grad(self, loss: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(self.params, grads)])


def estimator_check(score: torch.Tensor, exact: torch.Tensor, group: int, reps: int = 2000,
                    generator: torch.Generator | None = None) -> dict:
    """``score`` (K, n) group-mean score gradients of the minimized objective;
    ``exact`` (K, n) grad J_t on the same batches. The estimator's
    expectation is the target -c grad J, c = (G - 1) / G, so the projection
    ratio of the summed score gradients on the summed target is 1 for a
    correct estimator; its interval resamples batches (the target direction
    held fixed)."""
    c = (group - 1) / group
    target = -c * exact
    noise = score - target
    k = score.shape[0]
    mean_score, mean_target = score.mean(0), target.mean(0)
    signal = float(target.square().sum(1).mean())
    var = float(noise.square().sum(1).mean())
    snr = signal / var
    u = mean_target / mean_target.norm()
    s, t = score @ u, target @ u
    idx = torch.randint(0, k, (reps, k), generator=generator, device=score.device)
    ratios = s[idx].sum(1) / t[idx].sum(1)
    return {"cos_mean": float(F.cosine_similarity(mean_score, mean_target, dim=0)),
            "projection_ratio": float(s.sum() / t.sum()),
            "projection_ratio_ci95": [float(ratios.quantile(0.025)), float(ratios.quantile(0.975))],
            "per_batch_cos": float(F.cosine_similarity(score, target, dim=1).mean()),
            "snr_exact": snr, "cos_predicted": (k * snr / (1 + k * snr)) ** 0.5,
            "score_norm": float(score.norm(dim=1).mean()), "exact_norm": float(target.norm(dim=1).mean())}


def bootstrap_ci(x: torch.Tensor, reps: int, generator: torch.Generator) -> list[float]:
    idx = torch.randint(0, len(x), (reps, len(x)), generator=generator, device=x.device)
    means = x[idx].mean(1)
    return [float(means.quantile(0.025)), float(means.quantile(0.975))]


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the diagnostic runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    pre = load_pretrained(args.pretrain, device, arm="token")
    actor, env = pre.model, pre.env
    if not isinstance(env, TextEnv):
        raise SystemExit("the diagnostic runs on DeepMind episodes")
    heldout = [env.corpus.splits[s] for s in ("dev", "sealed")]
    plan = make_plan(env.train, heldout, subset=args.plan_size, seed=args.plan_seed)
    if args.batches * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds fewer prompts than the diagnostic asks for")
    # Outside the plan: the lowest-hash eligible questions after the plan's, in the planner's order.
    wider = make_plan(env.train, heldout, subset=args.plan_size + args.eval_prompts, seed=args.plan_seed)
    used = set(plan.indices)
    eval_index = [i for i in wider.indices if i not in used]
    if len(eval_index) != args.eval_prompts:
        raise SystemExit("the evaluation prompts are not the plan's complement")
    evaluation = env.train.select(np.array(eval_index))
    contract = {"stage": "token_step_response", **env.contract(), "model": pre.contract["token"],
                "parents": {"pretrain": pre.digest}, "prompt_plan": plan.contract(),
                "evaluation_prompts": {"rule": "eligible train pool outside the plan: the next lowest-hash "
                                               "questions of make_plan(plan_size + n)",
                                       "n": len(eval_index),
                                       "sha256": hashlib.sha256(json.dumps(eval_index).encode()).hexdigest()},
                "diagnostic": {k: getattr(args, k) for k in ("temperatures", "kls", "batches", "prompts", "group",
                                                              "eval_prompts", "samples", "seed")} | {"pools": POOLS}}
    run = Run(args.run_dir, contract)
    actor.eval().requires_grad_(False)
    params = [p for name in ACTOR_MODULES["token"] for p in getattr(actor, name).parameters()]
    assert all(p is not actor.embed.weight for p in params)
    for p in params:
        p.requires_grad_(True)
    flat = Params(params)
    temps = sorted(set(args.temperatures))
    data = torch.Generator(device=device)
    boot = torch.Generator(device=device).manual_seed(args.seed + 7)

    # -- the evaluation set at the parent -------------------------------------
    chunks = [evaluation.select(np.arange(i, min(i + args.chunk, len(evaluation))))
              for i in range(0, len(evaluation), args.chunk)]
    gold_chunks = [gold_rollout(env, c, device) for c in chunks]

    @torch.no_grad()
    def expected() -> torch.Tensor:
        """(len(temps), N) expected reward per evaluation prompt."""
        return torch.cat([gold_logp(actor, g, temps).exp() for g in gold_chunks], 1)

    @torch.no_grad()
    def greedy() -> tuple[torch.Tensor, list[EpisodeRollout]]:
        runs = [env.token_rollout(actor, c) for c in chunks]
        return torch.cat([r.rewards.float() for r in runs]), runs

    @torch.no_grad()
    def greedy_flips(states: list[EpisodeRollout]) -> float:
        """Fraction of the parent's greedy decisions on the evaluation set that change."""
        changed = total = 0
        for ro in states:
            new = token_logits(actor, ro, 1.0).argmax(-1)
            changed += int(((new != ro.tokens) & ro.valid).sum())
            total += int(ro.valid.sum())
        return changed / total

    j0 = expected()
    g0, parent_greedy = greedy()
    parent = {"greedy_accuracy": float(g0.mean())}
    for ti, t in enumerate(temps):
        sampled = []
        with torch.no_grad():
            for ci, c in enumerate(chunks):
                data.manual_seed((args.seed << 32) + (1 << 30) + (ti << 20) + ci)
                sampled.append(env.token_rollout(actor, c, temperature=t, generator=data, group=args.samples)
                               .rewards.float().view(-1, args.samples).mean(1))
        sampled = torch.cat(sampled)
        parent[f"t{t}"] = {"expected_reward_canonical": float(j0[ti].mean()), "sampled_reward": float(sampled.mean()),
                           "canonical_gap": float(sampled.mean() - j0[ti].mean()),
                           "sampled_minus_canonical_ci95": bootstrap_ci(sampled - j0[ti], args.bootstrap, boot)}
    run.log(0, {k: v for k, v in parent.items() if not isinstance(v, dict)}
            | {f"{t}/{k}": v for t, d in parent.items() if isinstance(d, dict) for k, v in d.items()
               if not isinstance(v, list)}, kind="parent")
    print("parent: " + json.dumps(parent), flush=True)

    summary = {"parent": parent, "temperatures": {}}
    for ti, t in enumerate(temps):
        # -- gradients on the plan's first batches ---------------------------
        rollouts, score, exact, sft = [], [], [], []
        for i in range(args.batches):
            prompts = env.train.select(plan.indices[i * args.prompts:(i + 1) * args.prompts])
            data.manual_seed((args.seed << 32) + i)  # the one-pass runs' iteration-i seed
            with torch.no_grad():
                ro = env.token_rollout(actor, prompts, temperature=t, generator=data, group=args.group)
                old = token_logits(actor, ro, t).log_softmax(-1)
            rollouts.append(ro)
            score.append(flat.grad(token_terms(actor, ro, old, t, "score")["objective"]))
            gold = gold_rollout(env, prompts, device)
            exact.append(flat.grad(gold_logp(actor, gold, [t])[0].exp().mean()))
            if i >= args.batches - SFT_POOL:
                sft.append(flat.grad(token_terms(actor, ro, old, t, "sft", env.gold_sequences(prompts, device))
                                     ["objective"]))
        score, exact, sft = torch.stack(score), torch.stack(exact), torch.stack(sft)
        check = estimator_check(score, exact, args.group, args.bootstrap, boot)
        rewards = torch.stack([r.rewards.float() for r in rollouts])
        means = rewards.view(args.batches, -1, args.group).mean(-1)
        check |= {"train_reward": float(rewards.mean()),
                  "mixed_groups": float(((means > 0) & (means < 1)).float().mean())}
        print(f"t={t} estimator check: " + json.dumps(check), flush=True)
        scale = score.square().mean(0).sqrt() + EPS
        # (name, pool, replicate, direction, KL batch, single): a single direction gets prompt-bootstrap intervals.
        directions = []
        for size, reps in POOLS:
            for r in range(reps):
                directions.append((f"score_pool{size}", size, r, score[r * size:(r + 1) * size].mean(0) / scale,
                                   (r + 1) * size - 1, False))
        last = args.batches - 1
        c = (args.group - 1) / args.group
        directions += [(f"score_pool{args.batches}", args.batches, 0, score.mean(0) / scale, last, True),
                       ("exact", args.batches, 0, -c * exact.mean(0) / scale, last, True),
                       (f"sft_pool{SFT_POOL}", SFT_POOL, 0, sft.mean(0) / (sft.square().mean(0).sqrt() + EPS), last,
                        True)]
        del score, exact, sft
        olds: dict[int, torch.Tensor] = {}

        def parent_logp(batch: int) -> torch.Tensor:
            """The parent's log-policy on a gradient batch's rollout states."""
            if batch not in olds:
                flat.set(flat.origin)
                with torch.no_grad():
                    olds[batch] = token_logits(actor, rollouts[batch], t).log_softmax(-1)
            return olds[batch]

        steps = []
        for name, size, rep, d, kl_batch, single in directions:
            old = parent_logp(kl_batch)
            alpha = 1e-4
            for kappa in sorted(args.kls, reverse=True):
                for _ in range(3):  # KL grows as alpha^2 for small steps: rescale, then check
                    flat.set(flat.origin - alpha * d)
                    with torch.no_grad():
                        terms = token_terms(actor, rollouts[kl_batch], old, t, "score")
                    kl = float(terms["kl"])
                    alpha *= (kappa / kl) ** 0.5 if kl > 0 else 2.0
                flat.set(flat.origin - alpha * d)
                with torch.no_grad():
                    terms = token_terms(actor, rollouts[kl_batch], old, t, "score")
                j = expected()
                acc, _ = greedy()
                row = {"direction": name, "pool": size, "replicate": rep, "kappa": kappa, "alpha": alpha,
                       "kl": float(terms["kl"]), "flip_batch": float(terms["flip_rate"]),
                       "flip_greedy_eval": greedy_flips(parent_greedy),
                       "d_greedy": float((acc - g0).mean())}
                for tj, tt in enumerate(temps):
                    row[f"dJ_t{tt}"] = float((j[tj] - j0[tj]).mean())
                if single:
                    row["d_greedy_ci95"] = bootstrap_ci(acc - g0, args.bootstrap, boot)
                    for tj, tt in enumerate(temps):
                        row[f"dJ_t{tt}_ci95"] = bootstrap_ci(j[tj] - j0[tj], args.bootstrap, boot)
                steps.append(row)
                print(f"t={t} " + json.dumps(row), flush=True)
        flat.set(flat.origin)
        table = {}
        for row in steps:
            key = f"{row['direction']}/kl{row['kappa']}"
            table.setdefault(key, []).append(row)
        aggregate = {}
        for key, rows in table.items():
            out = {"replicates": len(rows)}
            for m in ["kl", "flip_batch", "flip_greedy_eval", "d_greedy"] + [f"dJ_t{tt}" for tt in temps]:
                v = np.array([r[m] for r in rows])
                out[m] = float(v.mean())
                if len(rows) > 1:
                    out[f"{m}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
            aggregate[key] = out
        kappas = sorted(args.kls, reverse=True)
        for key, out in aggregate.items():
            name, kappa = key.split("/kl")
            run.log(kappas.index(float(kappa)), out, kind=f"t{t}/{name}")  # step: KL rank, largest first
        summary["temperatures"][str(t)] = {"estimator_check": check, "aggregate": aggregate, "steps": steps}
        run.log(ti, {k: v for k, v in check.items() if not isinstance(v, list)}, kind=f"estimator_check_t{t}")
        del rollouts, olds
        torch.cuda.empty_cache()
    (run.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    run.close()


if __name__ == "__main__":
    main()
