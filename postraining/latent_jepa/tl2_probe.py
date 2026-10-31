"""TL2: can a state-conditioned head predict TL1's thought shift on prompts it never saw (CUDA; queue through mlq)?

One closed-form linear head on frozen a100: weighted ridge of each thought's noise on its state h, by MaxRL's positive
weights, so f(h) estimates the per-state mean of TL1's per-prompt shift. Thoughts become mu + sigma(h) (gain f(h) + eps);
answers and weights don't change. A second head fits the same data under weights permuted within the prompt, the null.
Ridge and gain are chosen on dev; sealed is read once at that choice. Reading rule: NOTES.md 2026-10-30."""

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
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .think_select_probe import MULTI_OP
from .tilt_head_probe import NormalEquations
from .tl0_probe import GROUP, POSITIONS, THINK
from .tl1_probe import permuted

SCHEMA = "latent_tl2/v1"
SEED_DOMAIN = 0x712 << 40
PROMPTS = 64
RIDGES = (1e-3, 1e-1)
GAINS = (1.0, 2.0, 4.0, 8.0, 16.0)


class ShiftedThoughts:
    """A ``std`` that remembers the state it read, and the ``noise_map`` that shifts thoughts by sigma(h) gain f(h).
    The rollout calls them in that order at every slot. ``sampled`` False is the deterministic policy: no eps anywhere."""

    def __init__(self, std, beta: torch.Tensor | None, gain: float, sampled: bool):
        self.std, self.beta, self.gain, self.sampled, self.h = std, beta, gain, sampled, None

    def __call__(self, h):
        self.h = h
        return self.std(h)

    def noise(self, kind, mu, scale, eps):
        z = mu + scale * eps if self.sampled else mu
        if kind != "thought" or self.beta is None:
            return z
        x = torch.cat([self.h.float(), torch.ones_like(self.h[..., :1]).float()], -1)
        return z + self.gain * scale * (x @ self.beta.float()).to(mu.dtype)


def main(argv=None):
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=27000)
    ap.add_argument("--batches", type=int, default=600)
    ap.add_argument("--check-batches", type=int, default=8)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    if args.start < contract["prefix"]["size"] // PROMPTS + iteration:
        raise SystemExit("--start reaches batches the policy has seen")
    if (args.start + args.batches + args.check_batches) * PROMPTS > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")

    def train_prompts(b):
        return env.train.select(plan.indices[(args.start + b) * PROMPTS:(args.start + b + 1) * PROMPTS])

    def sampled_q(prompts, seed, shifted):
        lattice = env.answer_lattice(prompts, GROUP, device)
        ro = env.rollout(actor, decoder, prompts, std=shifted, group=GROUP, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=shifted.noise)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1)

    with torch.no_grad():
        fit, null = None, None
        shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
        plain = ShiftedThoughts(std, None, 0.0, True)
        for b in range(args.batches):
            ro, q = sampled_q(train_prompts(b), SEED_DOMAIN + b, plain)
            h = latent_policy(actor, std, ro, states=True)[2][:, :THINK]
            w = tilt_weights(q.view(-1, GROUP))
            x, y = h.reshape(-1, h.shape[-1]), ro.think_noise.reshape(-1, ro.think_noise.shape[-1])
            if fit is None:
                fit, null = NormalEquations(x.shape[-1], y.shape[-1], device), NormalEquations(x.shape[-1], y.shape[-1], device)
            fit.add(x, y, w.reshape(-1).repeat_interleave(THINK))
            null.add(x, y, permuted(w, shuffle).reshape(-1).repeat_interleave(THINK))
        fit_seconds = time.perf_counter() - started
        print("fit", round(fit_seconds), flush=True)
        betas = {ridge: fit.solve(ridge) for ridge in RIDGES}
        null_betas = {ridge: null.solve(ridge) for ridge in RIDGES}
        env_eval = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS)
        panels = {s: corpus.splits[s].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0) for s in ("dev", "sealed")}

        def det(split, beta, gain):
            ep, shifted = panels[split], ShiftedThoughts(std, beta, gain, False)
            return torch.cat([env_eval.rollout(actor, decoder, ep.select(np.arange(s, min(s + 256, len(ep)))), std=shifted, noise_map=shifted.noise,
                                               thought_noise=False, answer_noise=False, generator=torch.Generator(device=device).manual_seed(0)).rewards.float().cpu()
                              for s in range(0, len(ep), 256)]).numpy()

        base = {s: det(s, None, 0.0) for s in panels}
        reference = np.concatenate([env_eval.rollout(actor, decoder, panels["dev"].select(np.arange(s, min(s + 256, len(panels["dev"]))))).rewards.float().cpu().numpy()
                                    for s in range(0, min(1024, len(panels["dev"])), 256)])
        if not np.array_equal(reference, base["dev"][:len(reference)]):
            raise SystemExit("the wrapped deterministic rollout differs from the plain one")
        rng = np.random.default_rng(0)
        summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "fit_batches": [args.start, args.start + args.batches], "fit_seconds": fit_seconds,
                   "base": {s: float(v.mean()) for s, v in base.items()}, "dev_grid": {},
                   "beta_rms": {str(r): float(b.pow(2).mean().sqrt()) for r, b in betas.items()}}
        best, best_score = None, -1.0
        for ridge, beta in betas.items():
            for gain in GAINS:
                r = det("dev", beta, gain)
                summary["dev_grid"][f"{ridge}_{gain}"] = paired(r, base["dev"], rng)
                print(ridge, gain, round(float(r.mean()), 4), flush=True)
                if r.mean() > best_score:
                    best, best_score = (ridge, gain), float(r.mean())
        ridge, gain = best
        summary["chosen"] = {"ridge": ridge, "gain": gain}
        for split in panels:
            r, n, m = det(split, betas[ridge], gain), det(split, null_betas[ridge], gain), np.array(panels[split].modules)
            multi = np.isin(m, MULTI_OP)
            summary[split] = {"det": float(r.mean()), "minus_base": paired(r, base[split], rng), "minus_null": paired(r, n, rng), "null_minus_base": paired(n, base[split], rng),
                              "multi_base": float(base[split][multi].mean()), "multi_minus_base": paired(r[multi], base[split][multi], rng),
                              "modules": {x: float(r[m == x].mean() - base[split][m == x].mean()) for x in sorted(set(m))}}
            np.savez_compressed(args.out / f"{split}.npz", base=base[split], shifted=r, null=n, modules=m)
        # Fresh training prompts on the training reward, the units of TL1's oracle shift, across the gains.
        summary["fresh_train"] = {}
        heads = {"plain": ShiftedThoughts(std, None, 0.0, True)}
        for g in GAINS:
            heads[f"head_{g}"], heads[f"null_{g}"] = ShiftedThoughts(std, betas[ridge], g, True), ShiftedThoughts(std, null_betas[ridge], g, True)
        out = {name: [] for name in heads}
        anys = {name: [] for name in heads}
        for b in range(args.check_batches):
            prompts = train_prompts(args.batches + b)
            for name, shifted in heads.items():
                q = sampled_q(prompts, SEED_DOMAIN + args.batches + b, shifted)[1]
                out[name].append(q.view(-1, GROUP).mean(1).cpu())
                anys[name].append(maxrl_coefficients(q, GROUP).any_success.cpu())
        cat = {name: torch.cat(v).numpy() for name, v in out.items()}
        catF = {name: torch.cat(v).numpy() for name, v in anys.items()}
        summary["fresh_train"]["plain"] = float(cat["plain"].mean())
        for g in GAINS:
            summary["fresh_train"][str(g)] = {"head_minus_plain": paired(cat[f"head_{g}"], cat["plain"], rng), "head_minus_null": paired(cat[f"head_{g}"], cat[f"null_{g}"], rng),
                                              "null_minus_plain": paired(cat[f"null_{g}"], cat["plain"], rng), "F_minus_plain": paired(catF[f"head_{g}"], catF["plain"], rng)}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "dev_grid"})[:3000], flush=True)


if __name__ == "__main__":
    main()
