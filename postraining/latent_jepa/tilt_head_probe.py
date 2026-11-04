"""How much of FM0's per-prompt Gaussian tilt generalizes from the predictor state (CUDA; queue through mlq)?

One closed-form linear head on frozen T0: weighted ridge of the rollout's noise on its state h, by MaxRL's positive
weights, so f(h) estimates the per-state mean of the one-step tilt. The policy becomes mu + gain sigma(h) f(h). The
same direction a score step on the last layer follows, solved to convergence on one frozen batch of states rather
than walked. Ridge and gain are chosen on dev; sealed is read once at that choice. No BPTT, no new rollouts at
inference, one extra matrix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .fm0_law_gap_probe import tilt_weights
from .marginal import expected_exact_match
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .think_select_probe import MULTI_OP

SCHEMA = "latent_tilt_head/v1"
SEED_DOMAIN = 0x71E7 << 40
GROUP = 16
PROMPTS = 64
RIDGES = (1e-3, 1e-1, 1e1)
GAINS = (0.25, 0.5, 1.0, 2.0, 4.0)


class TiltedMean(torch.nn.Module):
    """A mean head plus gain sigma(h) f(h); gain 0 is the head."""

    def __init__(self, head, std, beta: torch.Tensor, gain: float):
        super().__init__()
        self.head, self.std, self.gain = head, std, gain
        self.register_buffer("beta", beta.float())

    def forward(self, h, valid=None, track=False):
        mu = self.head(h, valid, track)
        x = torch.cat([h.float(), torch.ones_like(h[..., :1]).float()], -1)
        return mu + self.gain * self.std(h).to(mu.dtype) * (x @ self.beta).to(mu.dtype)


class NormalEquations:
    """X'WX and X'WY of a weighted regression with an intercept, accumulated in float64."""

    def __init__(self, features: int, targets: int, device):
        self.xx = torch.zeros(features + 1, features + 1, dtype=torch.float64, device=device)
        self.xy = torch.zeros(features + 1, targets, dtype=torch.float64, device=device)
        self.weight = 0.0

    def add(self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor):
        x = torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64, device=x.device)], 1)
        scaled = x * w[:, None].double()
        self.xx += scaled.T @ x
        self.xy += scaled.T @ y.double()
        self.weight += float(w.sum())

    def solve(self, ridge: float) -> torch.Tensor:
        """Ridge relative to the mean feature variance; the intercept isn't shrunk."""
        d = self.xx.shape[0]
        penalty = ridge * self.xx.diagonal()[:-1].mean() * torch.eye(d, dtype=torch.float64, device=self.xx.device)
        penalty[-1, -1] = 0
        return torch.linalg.solve(self.xx + penalty, self.xy)


def main(argv=None):
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--start", type=int, default=24000)
    ap.add_argument("--batches", type=int, default=1500)
    ap.add_argument("--check-batches", type=int, default=50)
    ap.add_argument("--think-slots", type=int, default=0)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "t0", args.checkpoint, args, device)
    plan = make_plan(env.train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one this policy trained on")
    if args.start < contract["prefix"]["size"] // PROMPTS + iteration:
        raise SystemExit("--start reaches batches the policy has seen")
    if (args.start + args.batches + args.check_batches) * PROMPTS > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")

    def train_prompts(b):
        return env.train.select(plan.indices[(args.start + b) * PROMPTS:(args.start + b + 1) * PROMPTS])

    def rollout(prompts, seed, model):
        lattice = env.answer_lattice(prompts, GROUP, device)
        ro = env.rollout(model, decoder, prompts, std=std, group=GROUP, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed))
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1)

    with torch.no_grad():
        equations = None
        for b in range(args.batches):
            ro, q = rollout(train_prompts(b), SEED_DOMAIN + b, actor)
            h = latent_policy(actor, std, ro, states=True)[2]
            w = tilt_weights(q.view(-1, GROUP)).reshape(-1)
            rows = w[:, None].expand_as(ro.valid)[ro.valid]
            if equations is None:
                equations = NormalEquations(h.shape[-1], ro.noise.shape[-1], device)
            equations.add(h[ro.valid], ro.noise[ro.valid], rows)
        fit_seconds = time.perf_counter() - started
        print("fit", round(fit_seconds), "weight", equations.weight, flush=True)
        betas = {ridge: equations.solve(ridge) for ridge in RIDGES}
        env_eval = TextEnv(corpus, pre.env.max_answer)
        panels = {s: corpus.splits[s].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0) for s in ("dev", "sealed")}
        plain_head = actor.mu_proj

        def det(split):
            ep = panels[split]
            return torch.cat([env_eval.rollout(actor, decoder, ep.select(np.arange(s, min(s + 1024, len(ep))))).rewards.float().cpu()
                              for s in range(0, len(ep), 1024)]).numpy()

        base = {s: det(s) for s in panels}
        rng = np.random.default_rng(0)
        summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "fit_batches": [args.start, args.start + args.batches],
                   "fit_seconds": fit_seconds, "base": {s: float(v.mean()) for s, v in base.items()}, "dev_grid": {},
                   "beta_rms": {str(r): float(b.pow(2).mean().sqrt()) for r, b in betas.items()}}
        best, best_gain = None, -1.0
        for ridge, beta in betas.items():
            for gain in GAINS:
                actor.mu_proj = TiltedMean(plain_head, std, beta, gain)
                r = det("dev")
                summary["dev_grid"][f"{ridge}_{gain}"] = paired(r, base["dev"], rng)
                print(ridge, gain, round(float(r.mean()), 4), flush=True)
                if r.mean() > best_gain:
                    best, best_gain = (ridge, gain), float(r.mean())
        actor.mu_proj = TiltedMean(plain_head, std, betas[best[0]], best[1])
        summary["chosen"] = {"ridge": best[0], "gain": best[1]}
        for split in panels:
            r, m = det(split), np.array(panels[split].modules)
            multi = np.isin(m, MULTI_OP)
            summary[split] = {"det": float(r.mean()), "minus_base": paired(r, base[split], rng),
                              "multi_base": float(base[split][multi].mean()), "multi_minus_base": paired(r[multi], base[split][multi], rng),
                              "modules": {x: float(r[m == x].mean() - base[split][m == x].mean()) for x in sorted(set(m))}}
            np.savez_compressed(args.out / f"{split}.npz", base=base[split], tilted=r, modules=m)
        # Fresh training prompts against FM0's per-prompt oracle, on the training reward.
        tilted_q, plain_q = [], []
        tilted, env.static_kv = actor.mu_proj, False
        for b in range(args.check_batches):
            prompts = train_prompts(args.batches + b)
            actor.mu_proj = plain_head
            plain_q.append(rollout(prompts, SEED_DOMAIN + args.batches + b, actor)[1].view(-1, GROUP).mean(1).cpu())
            actor.mu_proj = tilted
            tilted_q.append(rollout(prompts, SEED_DOMAIN + args.batches + b, actor)[1].view(-1, GROUP).mean(1).cpu())
        a, c = torch.cat(tilted_q).numpy(), torch.cat(plain_q).numpy()
        summary["fresh_train_q"] = {"plain": float(c.mean()), "tilted": float(a.mean()), "minus": paired(a, c, rng)}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("dev_grid",)})[:2500], flush=True)


if __name__ == "__main__":
    main()
