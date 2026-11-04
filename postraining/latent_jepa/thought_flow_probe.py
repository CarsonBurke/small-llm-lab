"""FM2: can a head predict a reward tilt of thought noise from the state on unseen prompts, and does a flow add to a mean (CUDA; queue through mlq)?

Frozen K = 100 policy and TL2's fit prompts. Heads train on recorded (h, y), y the rollout's unit thought noise, and read
no gold at inference. Arms: ``flow``, a detached conditional flow in y on a trigonometric path from an independent
base, sampling rows by w = (N a)+, whose zero residual is exactly the behaviour law at every step count; ``mean``, the
same network as a weighted mean of y; ``*_null``, under weights permuted within the prompt; ``flow_w1``, uniform weights,
the fit's floor. Nothing differentiates through a thought, a solve or the backbone. Reading rule: NOTES.md 2026-11-02."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import TextEnv, load_pretrained
from .diagnostic_events import DiagnosticEvents
from .fm0_law_gap_probe import tilt_weights
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .think_select_probe import MULTI_OP
from .tl0_probe import GROUP, POSITIONS, THINK
from .tl1_probe import permuted

SCHEMA = "latent_thought_flow/v1"
SEED_DOMAIN = 0x7F2 << 40
PROMPTS = 64
WIDTH = 256
KEEP_ONE_IN = 12
GAINS = (1.0, 4.0, 8.0)
ARMS = ("flow", "flow_null", "flow_w1", "mean", "mean_null")


class Head(nn.Module):
    """r(y_t, t, h), or with ``flow`` False m(h). Zero-initialized output: behaviour at the start of any fit."""

    def __init__(self, hidden: int, latent: int, flow: bool):
        super().__init__()
        self.flow = flow
        self.input = nn.Linear(hidden + (latent + 2 if flow else 0), WIDTH)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)) for _ in range(3))
        self.output = nn.Linear(WIDTH, latent)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, h: torch.Tensor, y: torch.Tensor | None = None, t: torch.Tensor | None = None) -> torch.Tensor:
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-8)
        if self.flow:
            angle = (math.pi / 2) * t
            h = torch.cat([h, y, angle.cos(), angle.sin()], -1)
        x = self.input(h)
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)


def trig_pair(y0: torch.Tensor, y1: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(y_t, dy_t/dt). With independent standard normals y_t stays standard normal and E[dy_t/dt | y_t] = 0."""
    angle = (math.pi / 2) * t
    return angle.cos() * y0 + angle.sin() * y1, (math.pi / 2) * (angle.cos() * y1 - angle.sin() * y0)


def solve(head, h: torch.Tensor, y0: torch.Tensor, gain: float, nfe: int) -> torch.Tensor:
    """Midpoint-in-time Euler from the base; ``gain`` scales the residual, as a Gaussian shift's lambda does."""
    y = y0
    for k in range(nfe):
        t = torch.full_like(y[..., :1], (k + .5) / nfe)
        y = y + gain * head(h, y, t).to(y.dtype) / nfe
    return y


class HeadThoughts:
    """A ``std`` that remembers the state, and the ``noise_map`` that moves thoughts by a head. ``sampled`` False is
    the deterministic policy: the head's displacement alone from a fixed draw, and no answer noise. ``mean_thoughts``:
    no head and thoughts at their means with answers sampled, the contraction control."""

    def __init__(self, std, head, gain: float, sampled: bool, nfe: int = 8, mean_thoughts: bool = False):
        self.std, self.head, self.gain, self.sampled, self.nfe, self.h, self.mean_thoughts = std, head, gain, sampled, nfe, None, mean_thoughts
        self.fixed = None if sampled else torch.Generator(device="cuda").manual_seed(SEED_DOMAIN - 3)
        self.y_sum, self.y_rows = 0.0, 0

    @property
    def y_variance(self) -> float | None:
        return float(self.y_sum / self.y_rows) if self.y_rows else None

    def __call__(self, h):
        self.h = h
        return self.std(h)

    def noise(self, kind, mu, scale, eps):
        if kind != "thought":
            return mu + scale * eps if self.sampled else mu
        if self.head is None:
            return mu + scale * eps if self.sampled and not self.mean_thoughts else mu
        y0 = eps.float() if self.sampled else torch.randn(eps.shape, device=eps.device, generator=self.fixed, dtype=torch.float32)
        with torch.autocast("cuda", torch.bfloat16):
            if self.head.flow:
                y = solve(self.head, self.h.float(), y0, self.gain, self.nfe)
            else:
                y = y0 + self.gain * self.head(self.h.float()).float()
        self.y_sum, self.y_rows = self.y_sum + y.float().square().mean(), self.y_rows + 1
        if not self.sampled:  # the deterministic thought is the solve's displacement, exact at r = 0 and on the base's support
            y = y - y0
        return mu + scale * y.to(mu.dtype)


def fit_head(hs, ys, weights, args, *, flow: bool, seed: int, device) -> tuple[nn.Module, dict]:
    """Rows drawn by weight, a fixed target, Adam with cosine decay to zero, the average's weights returned."""
    torch.manual_seed(seed)
    head = Head(hs.shape[-1], ys.shape[-1], flow).to(device)
    average = copy.deepcopy(head).requires_grad_(False)
    opt = torch.optim.Adam(head.parameters(), lr=args.head_lr, fused=True)
    fit_rows = int(len(weights) * .95)
    cdf = weights[:fit_rows].double().cumsum(0)
    cdf = cdf / cdf[-1]
    generator = torch.Generator(device=device).manual_seed(seed)

    def step(h, y0, y1, t):
        with torch.autocast("cuda", torch.bfloat16):
            if flow:
                y_t, target = trig_pair(y0, y1, t)
                return (head(h, y_t, t).float() - target).square().sum(-1).mean()
            return (head(h).float() - y1).square().sum(-1).mean()

    step = torch.compile(step, fullgraph=True)
    tail, started = [], time.perf_counter()
    for i in range(args.head_steps):
        for group in opt.param_groups:
            group["lr"] = args.head_lr * .5 * (1 + math.cos(math.pi * i / args.head_steps))
        pick = torch.searchsorted(cdf, torch.rand(args.head_batch, device=device, generator=generator, dtype=cdf.dtype)).clamp(max=len(cdf) - 1)
        y1 = ys[pick].float()
        loss = step(hs[pick].float(), torch.randn(y1.shape, device=device, generator=generator), y1, torch.rand(y1.shape[0], 1, device=device, generator=generator))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(head.parameters()), 1e-3)
        if i >= args.head_steps - 200:
            tail.append(loss.detach())
    # The rows' last 5%, drawn by the same weights: the average head against no residual, on the same draws.
    held = weights[fit_rows:].double().cumsum(0)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        pick = fit_rows + torch.searchsorted(held / held[-1], torch.rand(200000, device=device, generator=generator, dtype=held.dtype)).clamp(max=len(held) - 1)
        y1, h = ys[pick].float(), hs[pick].float()
        if flow:
            t = torch.rand(len(pick), 1, device=device, generator=generator)
            y_t, target = trig_pair(torch.randn(y1.shape, device=device, generator=generator), y1, t)
            out = average(h, y_t, t).float()
        else:
            target, out = y1, average(h).float()
        loss, zero = (out - target).square().sum(-1).mean(), target.square().sum(-1).mean()
    return average.eval(), {"train_loss_tail": float(torch.stack(tail).mean()), "held_loss": float(loss), "held_loss_at_zero_residual": float(zero), "seconds": time.perf_counter() - started}


def main(argv=None):
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=27000)
    ap.add_argument("--batches", type=int, default=600)
    ap.add_argument("--check-batches", type=int, default=16)
    ap.add_argument("--head-steps", type=int, default=8000)
    ap.add_argument("--head-batch", type=int, default=8192)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--seen-control", action="store_true", help="read the heads on prompts they were fit on, with new noise, and stop")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM2 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    events = DiagnosticEvents(args.out, __doc__)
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
    if args.start < contract["prefix"]["size"] // PROMPTS + iteration or (args.start + args.batches + args.check_batches) * PROMPTS > len(plan.indices):
        raise SystemExit("--start reaches seen batches, or the plan is too short")

    def train_prompts(b):
        return env.train.select(plan.indices[(args.start + b) * PROMPTS:(args.start + b + 1) * PROMPTS])

    def sampled_q(prompts, seed, thoughts):
        lattice = env.answer_lattice(prompts, GROUP, device)
        ro = env.rollout(actor, decoder, prompts, std=thoughts, group=GROUP, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=thoughts.noise)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1)

    with torch.no_grad():
        plain = HeadThoughts(std, None, 0.0, True)
        hs, ys, ws, ns = [], [], [], []
        shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
        keep = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 2)
        for b in range(args.batches):
            ro, q = sampled_q(train_prompts(b), SEED_DOMAIN + b, plain)
            h = latent_policy(actor, std, ro, states=True)[2][:, :THINK]
            w = tilt_weights(q.view(-1, GROUP))
            null = permuted(w, shuffle)
            pick = torch.rand(h.shape[:2], device=device, generator=keep) * KEEP_ONE_IN < 1
            hs.append(h[pick].half())
            ys.append(ro.think_noise[pick].half())
            ws.append(w.reshape(-1, 1).expand(-1, THINK)[pick].float())
            ns.append(null.reshape(-1, 1).expand(-1, THINK)[pick].float())
        hs, ys, ws, ns = torch.cat(hs), torch.cat(ys), torch.cat(ws), torch.cat(ns)
        collect_seconds = time.perf_counter() - started
        print("collected", len(hs), round(collect_seconds), flush=True)
        events.progress("collection", len(hs), collect_seconds)
    weights = {"flow": ws, "flow_null": ns, "flow_w1": torch.ones_like(ws), "mean": ws, "mean_null": ns}
    heads, fits = {}, {}
    for i, arm in enumerate(ARMS):
        heads[arm], fits[arm] = fit_head(hs, ys, weights[arm], args, flow=arm.startswith("flow"), seed=i, device=device)
        print(arm, fits[arm], flush=True)
        events.progress(f"fit_{arm}", 1, time.perf_counter() - started, 1)
    del hs, ys, ws, ns, weights

    rng = np.random.default_rng(0)
    if args.seen_control:
        # The prompts of the fit's first rows under draws it never saw: can the fit move q where it had the rewards?
        with torch.no_grad():
            def seen(thoughts):
                return np.concatenate([sampled_q(train_prompts(b), SEED_DOMAIN + 10**6 + b, thoughts)[1].view(-1, GROUP).mean(1).cpu().numpy() for b in range(args.check_batches)])

            base = seen(plain)
            summary = {"schema": SCHEMA, "control": "seen_prompts", "sha256": digest, "fits": fits, "seen_plain": float(base.mean())}
            reads = {"flow_law_nfe64": seen(HeadThoughts(std, heads["flow"], 1.0, True, nfe=64)), "flow_law_null_nfe64": seen(HeadThoughts(std, heads["flow_null"], 1.0, True, nfe=64))}
            for family in ("flow", "mean"):
                for gain in GAINS:
                    reads[f"{family}_{gain}"] = seen(HeadThoughts(std, heads[family], gain, True))
                    reads[f"{family}_null_{gain}"] = seen(HeadThoughts(std, heads[f"{family}_null"], gain, True))
            summary["minus_plain"] = {name: paired(value, base, rng) for name, value in reads.items()}
            summary["minus_null"] = {name: paired(value, reads[name.replace("_law_", "_law_null_") if "law" in name else name.replace("_", "_null_")], rng) for name, value in reads.items() if "null" not in name}
        summary["seconds"] = time.perf_counter() - started
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        events.summary(summary)
        np.savez_compressed(args.out / "seen.npz", base=base, **reads)
        print(json.dumps(summary), flush=True)
        return
    with torch.no_grad():
        def fresh(thoughts, batches):
            q, anys = [], []
            for b in batches:
                value = sampled_q(train_prompts(args.batches + b), SEED_DOMAIN + args.batches + b, thoughts)[1]
                q.append(value.view(-1, GROUP).mean(1).cpu())
                anys.append(maxrl_coefficients(value, GROUP).any_success.cpu())
            return torch.cat(q).numpy(), torch.cat(anys).numpy()

        select, report = range(args.check_batches // 2), range(args.check_batches // 2, args.check_batches)
        chosen = {}
        summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "fit_batches": [args.start, args.start + args.batches], "collect_seconds": collect_seconds,
                   "fits": fits, "head_parameters": sum(p.numel() for p in heads["flow"].parameters()), "selection": {}}
        # Gains are read as q above plain on half of the prompts, and every comparison on the other half.
        plain_q, _ = fresh(plain, select)
        for family in ("flow", "mean"):
            scores = {}
            for gain in GAINS:
                scores[gain] = paired(fresh(HeadThoughts(std, heads[family], gain, True), select)[0], plain_q, rng)
                summary["selection"][f"{family}_{gain}"] = scores[gain]
            chosen[family] = max(GAINS, key=lambda g: scores[g][0])
        summary["chosen"] = chosen
        print("chosen", chosen, summary["selection"], flush=True)

        base_q, base_any = fresh(plain, report)
        off_q, off_any = fresh(HeadThoughts(std, None, 0.0, True, mean_thoughts=True), report)
        floor_q, floor_any = fresh(HeadThoughts(std, heads["flow_w1"], 1.0, True, nfe=64), report)
        summary["fresh_plain"] = float(base_q.mean())
        summary["thoughts_at_mean"] = {"q": paired(off_q, base_q, rng), "F": paired(off_any, base_any, rng)}
        summary["floor_nfe64"] = {"q": paired(floor_q, base_q, rng), "F": paired(floor_any, base_any, rng)}
        reads = {}

        def read(name, arm, gain, nfe=8):
            thoughts = HeadThoughts(std, heads[arm], gain, True, nfe=nfe)
            reads[name] = fresh(thoughts, report)
            return {"q": paired(reads[name][0], base_q, rng), "F": paired(reads[name][1], base_any, rng), "y_variance": thoughts.y_variance}

        summary["fresh"] = {name: read(name, arm, gain, nfe) for name, arm, gain, nfe in (
            ("flow", "flow", chosen["flow"], 8), ("flow_null", "flow_null", chosen["flow"], 8),
            ("flow_nfe64", "flow", chosen["flow"], 64), ("flow_null_nfe64", "flow_null", chosen["flow"], 64),
            ("flow_law_nfe64", "flow", 1.0, 64), ("flow_law_null_nfe64", "flow_null", 1.0, 64),
            ("mean", "mean", chosen["mean"], 8), ("mean_null", "mean_null", chosen["mean"], 8))}
        for a, b, key in (("flow", "flow_null", "flow_minus_null"), ("flow_nfe64", "flow_null_nfe64", "flow_nfe64_minus_null"), ("flow_law_nfe64", "flow_law_null_nfe64", "flow_law_nfe64_minus_null"),
                          ("mean", "mean_null", "mean_minus_null"), ("flow_nfe64", "mean", "flow_nfe64_minus_mean"), ("flow_law_nfe64", "mean", "flow_law_nfe64_minus_mean")):
            summary[key] = paired(reads[a][0], reads[b][0], rng)
        np.savez_compressed(args.out / "fresh.npz", base=base_q, off=off_q, floor=floor_q, **{k: v[0] for k, v in reads.items()})

        env_eval = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS)
        panels = {s: corpus.splits[s].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0) for s in ("dev", "sealed")}

        def det(split, head, gain):
            ep, thoughts = panels[split], HeadThoughts(std, head, gain, False)
            return torch.cat([env_eval.rollout(actor, decoder, ep.select(np.arange(s, min(s + 256, len(ep)))), std=thoughts, noise_map=thoughts.noise,
                                               thought_noise=False, answer_noise=False, generator=torch.Generator(device=device).manual_seed(0)).rewards.float().cpu()
                              for s in range(0, len(ep), 256)]).numpy()

        for split in panels:
            base = det(split, None, 0.0)
            multi = np.isin(np.array(panels[split].modules), MULTI_OP)
            summary[split] = {"base": float(base.mean())}
            for family in ("flow", "mean"):
                r, n = det(split, heads[family], chosen[family]), det(split, heads[f"{family}_null"], chosen[family])
                summary[split][family] = {"nfe": 8, "det": float(r.mean()), "minus_base": paired(r, base, rng), "minus_null": paired(r, n, rng), "multi_minus_base": paired(r[multi], base[multi], rng)}
                np.savez_compressed(args.out / f"{split}_{family}.npz", base=base, head=r, null=n, modules=np.array(panels[split].modules))
        # One head evaluation against the rollout's real row count, the deployable cost.
        h, y = torch.zeros(1024, actor.cfg.dim, device=device), torch.zeros(1024, actor.cfg.latent_dim, device=device)
        t = torch.full((1024, 1), .5, device=device)
        tick = time.perf_counter()
        for _ in range(200):
            with torch.autocast("cuda", torch.bfloat16):
                heads["flow"](h, y, t)
        torch.cuda.synchronize()
        summary["head_seconds_per_eval_1024_rows"] = (time.perf_counter() - tick) / 200
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary)[:3000], flush=True)


if __name__ == "__main__":
    main()
