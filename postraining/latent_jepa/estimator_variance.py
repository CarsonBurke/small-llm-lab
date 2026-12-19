"""Frozen-policy gradient diagnostic for the latent RL estimators
(docs/latent_jepa/latent_jepa_rl_onepass_protocol_20261027.md, Amendment 3).

At the start policy (the 90k latent parent, its prototype decoder, the gate
critic as warm-started), every estimator's actor gradient is computed on the
same N rollout batches of the one-pass plan's first prompts, at each
exploration scale. Nothing is trained.

Unbiased estimators (the score function with any action-independent
baseline, with or without the exact-zero support mask) share one expected
gradient per scale, so they differ only in noise. Reported per estimator:

- ``snr``: |E g|^2 / tr Var g of one batch's gradient (E g estimated without
  its own-batch bias: (|sum g|^2 - sum |g|^2) / (N (N - 1)));
- ``split_cos``: the cosine between the means of the even and the odd
  batches, a direct read of the N/2-batch average's reliability;
- ``ref_cos``: the cosine with the reference, the pooled mean of the scale's
  unbiased estimators, taken across halves (estimator on one half,
  reference on the other, averaged both ways) so shared batch noise does not
  inflate it. For the critic estimators (pathwise, expected) this is the
  bias read: their mean direction against the unbiased one.

Plus per scale: reward, mixed-group fraction, support fraction and the
advantage second moment of each baseline. Summaries go to
``summary.json``, ``metrics.jsonl`` and the run's ``tensorboard/``.

    python -m postraining.latent_jepa.estimator_variance --run-dir ... --pretrain .../final.pt \\
        --critic .../gate/final.pt --batches 200 --scales 0.05 0.1 0.2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .env import TextEnv, load_pretrained
from .gate import load_grader
from . import policy as P
from .rl import (ACTOR_MODULES, CRITIC_BASELINES, candidate_tokens, candidate_values, latent_policy, latent_terms,
                 load_critic, masked_mean, score_advantage)
from .runs import Run
from .sft_onepass import make_plan

SCORE = [(b, mask) for b in ("group", "critic", "loo_critic") for mask in (False, True)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--decoder", type=Path)
    ap.add_argument("--critic", type=Path, required=True, help="the gate critic, used as the arms warm-start it")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--plan-size", type=int, default=768000)
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batches < 4 or args.batches % 2:
        ap.error("--batches must be even and at least 4 (two halves)")
    return args


class Moments:
    """Per-estimator gradient sums over even / odd batches and sum of |g|^2."""

    def __init__(self):
        self.sums, self.sq, self.n = [0, 0], 0.0, 0

    def add(self, g: torch.Tensor, half: int):
        self.sums[half] = self.sums[half] + g
        self.sq += float(g.square().sum())
        self.n += 1

    def means(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sums[0] / (self.n // 2), self.sums[1] / (self.n - self.n // 2)

    def summary(self, reference: tuple[torch.Tensor, torch.Tensor] | None) -> dict:
        total = self.sums[0] + self.sums[1]
        mean_sq = (float(total.square().sum()) - self.sq) / (self.n * (self.n - 1))
        var = self.sq / self.n - mean_sq
        a, b = self.means()
        out = {"snr": mean_sq / var, "split_cos": float(F.cosine_similarity(a, b, dim=0)),
               "grad_norm": (self.sq / self.n) ** 0.5}
        if reference is not None:
            out["ref_cos"] = 0.5 * float(F.cosine_similarity(a, reference[1], dim=0)
                                         + F.cosine_similarity(b, reference[0], dim=0))
        return out


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the diagnostic runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    pre = load_pretrained(args.pretrain, device, arm="latent")
    base, env = pre.model, pre.env
    if not isinstance(env, TextEnv):
        raise SystemExit("the diagnostic runs on DeepMind episodes")
    parents = {"pretrain": pre.digest}
    decoder, parents["decoder"] = load_grader(args.decoder, base, device)
    critic, parents["critic"], gate_scale, _, gate_pass = load_critic(args.critic, base, env, dict(parents), None,
                                                                      ungated=True)
    critic.eval().requires_grad_(False)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=args.plan_size,
                     seed=args.plan_seed)
    if args.batches * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds fewer prompts than the diagnostic asks for")
    contract = {"stage": "estimator_variance", **env.contract(), "model": pre.contract["config"],
                "parents": parents, "critic_gate_pass": gate_pass, "critic_gate_scale": gate_scale,
                "prompt_plan": plan.contract(),
                "diagnostic": {k: getattr(args, k) for k in ("scales", "batches", "prompts", "group", "candidates",
                                                              "seed")}}
    run = Run(args.run_dir, contract)
    actor = base.eval().requires_grad_(False)
    params = [p for name in ACTOR_MODULES["latent"] for p in getattr(actor, name).parameters()]
    for p in params:
        p.requires_grad_(True)

    def flat(loss: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])

    data = torch.Generator(device=device)
    summary, references = {}, {}
    for si, scale in enumerate(args.scales):
        with_critic = abs(scale - gate_scale) < 1e-12  # the critic was fit at the gate's scale only
        # A fresh std head: exactly the state-independent scale.
        k = base.cfg.latent_dim
        std = P.ThoughtStd(base.cfg.dim, k, scale).to(device).requires_grad_(False)
        names = [f"score_{b}{'_mask' if m else ''}" for b, m in SCORE if with_critic or b not in CRITIC_BASELINES]
        biased = ["pathwise", "expected"] if with_critic else []
        moments = {n: Moments() for n in names + biased}
        stats: dict[str, float] = {}
        for i in range(args.batches):
            prompts = env.train.select(plan.indices[i * args.prompts:(i + 1) * args.prompts])
            data.manual_seed((args.seed << 32) + (si << 24) + i)
            with torch.no_grad():
                ro = env.rollout(actor, decoder, prompts, std=std, generator=data, group=args.group)
                old = latent_policy(actor, std, ro)
            target = env.targets(prompts, args.group, device)
            region, support = torch.ones_like(ro.valid), env.gold_support(ro)
            width = ro.valid.shape[1]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                z, key_valid, _ = ro.sequence()
                plen = ro.prompt_latents.shape[1]
                values = critic.log_prob(critic(z, key_valid)[:, plen - 1:], target[:, None, :]).float().exp()
            g = ro.rewards.view(-1, args.group).mean(1)
            batch = {"reward": float(ro.rewards.mean()), "mixed_groups": float(((g > 0) & (g < 1)).float().mean()),
                     "support_fraction": float(masked_mean(support.float(), ro.valid)),
                     "value_prompt_sq_err": float((ro.rewards - values[:, 0]).square().mean())}
            for name, (b, mask) in zip([f"score_{b}{'_mask' if m else ''}" for b, m in SCORE], SCORE):
                if name not in moments:
                    continue
                adv = score_advantage(ro.rewards, args.group, b, values, width)
                m = ro.valid & support if mask else ro.valid
                batch[f"adv_row_sq/{name}"] = float(((adv.square() * m).sum(-1)).mean())
                objective = latent_terms(actor, std, critic, decoder, ro, old, target, "score", region,
                                         support=support if mask else None, advantage=adv)["objective"]
                moments[name].add(flat(objective), i % 2)
            if "pathwise" in moments:
                objective = latent_terms(actor, std, critic, decoder, ro, old, target, "pathwise", region,
                                         support=support)["objective"]
                moments["pathwise"].add(flat(objective), i % 2)
                candidates = candidate_tokens(decoder, old[0], args.candidates)
                expected = (candidates, candidate_values(critic, ro, candidates, decoder.prototypes, target))
                objective = latent_terms(actor, std, critic, decoder, ro, old, target, "expected", region,
                                         support=support, expected=expected)["objective"]
                moments["expected"].add(flat(objective), i % 2)
            for k, v in batch.items():
                stats[k] = stats.get(k, 0.0) + v / args.batches
        pooled = [moments[n].means() for n in names]
        reference = tuple(sum(p[h] for p in pooled) / len(pooled) for h in (0, 1))
        references[scale] = reference
        result = {"rollouts": stats, "estimators": {n: moments[n].summary(reference) for n in moments}}
        summary[str(scale)] = result
        flat_row = {**result["rollouts"], **{f"{k}/{n}": v for n, e in result["estimators"].items()
                                              for k, v in e.items()}}
        run.log(si, {"scale": scale, **flat_row}, kind="variance")
        print(f"scale {scale}: " + json.dumps(result, indent=1), flush=True)
    # Directions across scales: each scale's unbiased reference against the gate scale's, across halves.
    if gate_scale in references:
        r = references[gate_scale]
        for scale, q in references.items():
            summary[str(scale)]["reference_cos_vs_gate_scale"] = 0.5 * float(
                F.cosine_similarity(q[0], r[1], dim=0) + F.cosine_similarity(q[1], r[0], dim=0))
    (run.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    run.close()


if __name__ == "__main__":
    main()
