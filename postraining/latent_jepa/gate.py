"""Stage 4: build the critic from the latent model and run the frozen-policy
gate on the checkpoint's environment (``env.py``: SumTask or DeepMind
episodes). No actor update happens here.

1. Train C on hindsight labels from fresh rollouts of the frozen policy at
   exploration scale ``--scale``. Rollouts are branch groups (one shared
   prefix per prompt up to a random branch point below ``--max-branch``,
   then ``--group`` continuations), so outcome differences inside a group
   come from the latents at and after the branch: interventional data for
   C's z pathway.
2. Calibration on held-out prompts: C's p(a*) before any action against the
   empirical reach rate of a* over ``--continuations`` samples.
3. Directional test on held-out prefixes of one sampled base trajectory per
   prompt, at a slot per role of the environment (``env.roles``; SumTask:
   written partial digits and silent-span ends, DeepMind: the answer's first
   and a later latent). Perturb z_t by ``eps * sqrt(k) * scale`` (eps
   exploration-noise lengths) along C's gradient d p_C(a*) / d z_t (the
   natural gradient under isotropic exploration noise), along matched random
   directions, along the gradient for a wrong answer a' (specificity: the
   policy's own most frequent wrong answer from this prefix, else the
   environment's), and, with a prototype grader, toward the prototype of the
   gold next token where the prefix is still the gold one (the oracle: what
   the label alone says, reported); the toward-the-mean control removes eps
   of the sampled noise. Then branch ``--continuations`` continuations with
   common random numbers and measure the change in a*'s (and a''s) reach
   rate.

Pre-fixed pass criteria (``summarize``; written to gate.json): on the
environment's think roles, over all prefixes and over unreached prefixes
(base continuations never reached a*, and the decoded prefix is still the
gold one, so a* is reachable), the gradient direction raises a*'s reach
(cluster-bootstrap 95% lower bound > 0), beats the random and wrong-answer
directions by more than two prompt-clustered SEs, the wrong-answer direction
raises a''s own reach (lower bound > 0), and C's predicted change in p(a*)
ranks the measured change within prefixes (lower bound > 0).

    python -m postraining.latent_jepa.gate --run-dir ... --pretrain .../final.pt --scale S [--decoder ...]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .critic import Critic, critic_loss, event_support_reason
from .env import Rollout, load_pretrained
from .model import Decoder, PrototypeDecoder
from .runs import Run, load_parent, rng_state, set_rng_state, warmup_cosine


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tensorboard", type=Path)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--decoder", type=Path, help="decoder stage final.pt (inverse-anchor checkpoints only)")
    ap.add_argument("--scale", type=float, required=True, help="exploration noise per latent dimension")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-branch", type=int, help="branch points 0..max-1 (default: the environment's)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--eval-prompts", type=int, default=128)
    ap.add_argument("--continuations", type=int, default=32)
    ap.add_argument("--eps", default="0.5,1")
    ap.add_argument("--random-dirs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    return ap.parse_args(argv)


def load_grader(path: Path | None, model, device) -> tuple[Decoder | PrototypeDecoder, str]:
    """The frozen decoder that grades rollouts, and its lineage id. A
    prototype-anchor checkpoint is graded by its own prototypes (the decoder
    the pretraining geometry is built around; no decoder stage), anything
    else by a decoder-stage checkpoint."""
    if model.cfg.anchor == "prototype":
        if path is not None:
            raise SystemExit("a prototype-anchor checkpoint is graded by its own prototypes; drop --decoder")
        frozen = torch.nn.Parameter(model.prototypes.detach().clone(), requires_grad=False)
        return PrototypeDecoder(frozen).to(device).eval(), "pretrain_prototypes"
    if path is None:
        raise SystemExit("an inverse-anchor checkpoint needs a decoder-stage --decoder")
    return load_decoder(path, model.cfg, device)


def load_decoder(path: Path, cfg, device) -> tuple[Decoder, str]:
    state, digest = load_parent(path)
    if state["contract"]["stage"] != "decoder":
        raise SystemExit(f"{path} is not a decoder checkpoint")
    decoder = Decoder(cfg.latent_dim, cfg.vocab, state["hidden"]).to(device)
    decoder.load_state_dict(state["decoder"])
    return decoder.eval().requires_grad_(False), digest


def ranks(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (ties share the mean of their positions)."""
    values, inverse, counts = x.unique(return_inverse=True, return_counts=True)
    upper = counts.cumsum(0).double()
    return (upper - (counts.double() - 1) / 2 - 1)[inverse]


def spearman(x: torch.Tensor, y: torch.Tensor, strata: torch.Tensor | None = None) -> float:
    """Correlate global average ranks, optionally centred within strata.

    With ``strata`` this is a partial global-rank correlation. It does not
    separately rank the observations within each prefix.
    """
    rx, ry = ranks(x), ranks(y)
    if strata is None:
        rx, ry = rx - rx.mean(), ry - ry.mean()
    else:
        for s in strata.unique():
            m = strata == s
            rx[m] -= rx[m].mean()
            ry[m] -= ry[m].mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp(min=1e-12))


def cluster_weights(clusters: torch.Tensor, draws: int) -> torch.Tensor:
    """(draws, rows) multiplicities of a prompt-level cluster bootstrap."""
    g = torch.Generator().manual_seed(0)
    ids, inverse = clusters.unique(return_inverse=True)
    counts = torch.zeros(draws, len(ids))
    counts.scatter_add_(1, torch.randint(len(ids), (draws, len(ids)), generator=g), torch.ones(draws, len(ids)))
    return counts[:, inverse]


def mean_lower(x: torch.Tensor, clusters: torch.Tensor, draws: int = 2000) -> float:
    """2.5th percentile (two-sided 95%) of the mean under the cluster bootstrap."""
    w = cluster_weights(clusters, draws)
    return float(((w @ x.float()) / w.sum(1)).quantile(0.025))


def spearman_lower(x: torch.Tensor, y: torch.Tensor, strata: torch.Tensor, clusters: torch.Tensor,
                   draws: int = 1000) -> float:
    """Cluster-bootstrap 2.5th percentile of centred global-rank correlation.

    Global ranks are fixed from the full sample and centred within strata;
    observations are not re-ranked within prefixes or bootstrap draws. The
    resulting weighted correlation keeps each draw a matrix product.
    """
    rx, ry = ranks(x).float(), ranks(y).float()
    for s in strata.unique():
        m = strata == s
        rx[m] -= rx[m].mean()
        ry[m] -= ry[m].mean()
    w = cluster_weights(clusters, draws)
    num = w @ (rx * ry)
    den = ((w @ rx.square()) * (w @ ry.square())).sqrt().clamp(min=1e-12)
    return float((num / den).quantile(0.025))


@torch.no_grad()
def calibration(env, model, decoder, critic, prompts, scale, continuations, seed) -> dict[str, float]:
    device = next(model.parameters()).device
    run = env.rollout(model, decoder, prompts, noise_scale=scale, group=continuations,
                      generator=torch.Generator(device=device).manual_seed(seed))
    reach = run.rewards.view(-1, continuations).mean(1)
    target = env.targets(prompts, 1, device)
    # Value before any action: the critic's output at the prompt's end.
    h = critic(run.prompt_latents[::continuations].float(), run.prompt_valid[::continuations])[:, -1]
    p = critic.log_prob(h, target).exp()
    z, key_valid, scored = run.sequence()
    fit = float(critic_loss(critic, z, key_valid, scored, env.reached(run)))
    buckets = {}
    for lo, hi in ((0, 1e-9), (1e-9, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        m = (reach >= lo) & (reach < hi)
        if m.any():
            buckets[f"calib/p_at_reach_{lo:g}_{hi:g}"] = float(p[m].mean())
            buckets[f"calib/count_reach_{lo:g}_{hi:g}"] = float(m.sum())
    # Brier against the binomial estimate, minus its sampling variance.
    noise = reach * (1 - reach) / (continuations - 1)
    return {"calib/reach": float(reach.mean()), "calib/p_astar": float(p.mean()),
            "calib/brier_debiased": float(((p - reach).square() - noise).mean()), "calib/hindsight_ce": fit,
            "calib/corr": float(torch.corrcoef(torch.stack([p, reach]))[0, 1]) if reach.std() > 0 else 0.0,
            **buckets}


def own_wrong(answers: list, gold, fallback):
    """The most frequent parseable answer other than ``gold`` among a
    prefix's continuations (ties: first seen), else ``fallback``."""
    counts = Counter(a for a in answers if a is not None and a != gold)
    return counts.most_common(1)[0][0] if counts else fallback


def select_wrong(answers: list, gold, fallback, reason) -> dict:
    """Select a codec-exact, structurally supported named wrong event.

    ``reason(answer)`` returns None for supported targets or an exclusion
    reason. The selected critic event and the exact rollout event must agree;
    overlength answers cannot stand in for the aggregate NULL class.
    """
    rejected = Counter()
    eligible = []
    reasons = {}

    def checked(answer):
        if answer not in reasons:
            reasons[answer] = reason(answer)
        return reasons[answer]

    for answer in answers:
        if answer == gold:
            continue
        why = checked(answer)
        if why is None:
            eligible.append(answer)
        else:
            rejected[why] += 1
    fallback_reason = "same_as_gold" if fallback == gold else checked(fallback)
    usable_fallback = fallback if fallback_reason is None else None
    chosen = own_wrong(eligible, gold, usable_fallback)
    return {"answer": chosen,
            "source": "own" if eligible else "fallback" if chosen is not None else "abstain",
            "eligible_own_samples": len(eligible), "excluded_own_samples": dict(rejected),
            "fallback_rejection": fallback_reason}


def directional(env, model, decoder, critic, prompts, scale, args) -> tuple[dict, list[dict]]:
    device = next(model.parameters()).device
    k = model.cfg.latent_dim
    c = args.continuations
    g = torch.Generator(device=device).manual_seed(args.seed + 12)
    target = env.targets(prompts, 1, device)
    allowed = torch.isfinite(critic.grammar.detach()).cpu().tolist()
    for row, symbols in enumerate(target.cpu().tolist()):
        if event_support_reason(symbols, allowed) is not None:
            raise ValueError(f"gold target {row} is outside the loaded critic's grammar")
    gold_answers = env.answers(prompts)
    gold_tokens = env.gold_tokens(prompts)
    fallback = env.wrong(prompts, g)
    prototypes = decoder.prototypes.detach().float() if isinstance(decoder, PrototypeDecoder) else None
    with torch.no_grad():
        base = env.rollout(model, decoder, prompts, noise_scale=scale,
                           generator=torch.Generator(device=device).manual_seed(args.seed + 11))
    plen = base.prompt_latents.shape[1]
    positions = env.role_positions(base, g)
    records = []
    for role in env.roles:
        slots = positions[role]
        for t in slots[slots >= 0].unique().tolist():
            rows = (slots == t).nonzero()[:, 0]
            sub = env.select(prompts, rows)
            prefix = base.latents[rows, : t + 1]
            pl, pv = base.prompt_latents[rows], base.prompt_valid[rows]
            key_valid = torch.cat([pv, torch.ones(len(rows), t + 1, dtype=torch.bool, device=device)], 1)
            written = [base.tokens[r, :t].tolist() for r in rows.tolist()]
            remaining = [env.remaining_steps(sub, i, w, model.cfg.max_len) for i, w in enumerate(written)]
            recoverable = [env.target_reason(gold_answers[r], w, n) is None
                           for w, n, r in zip(written, remaining, rows.tolist())]
            on_gold = [w == gold_tokens[r][:t] and t < len(gold_tokens[r]) for w, r in zip(written, rows.tolist())]
            seed = args.seed + 100 + t

            @torch.no_grad()
            def reach(zt, draw=seed):
                p = prefix.clone()
                p[:, t] = zt
                out = env.rollout(model, decoder, sub, noise_scale=scale, prefix=p, group=c,
                                  generator=torch.Generator(device=device).manual_seed(draw))
                h = critic(torch.cat([pl, p], 1), key_valid)[:, plen + t]
                pc = critic.log_prob(h, target[rows]).exp()
                return (out.rewards.view(-1, c).mean(1).cpu(),
                        [out.answers[i * c:(i + 1) * c] for i in range(len(rows))],
                        pc.cpu(), h, out.tokens[::c, t].cpu())

            # Selection (unreached or not, and a') reads an independent draw of
            # continuations, so neither is conditioned on the noise the
            # directions are measured against.
            base_reach, answers_sel, _, _, _ = reach(prefix[:, t], seed + 50_000)
            r0, answers0, p0, h0, token0 = reach(prefix[:, t])
            def target_reason(answer, written, remaining):
                reason = env.target_reason(answer, written, remaining)
                if reason is not None:
                    return reason
                return event_support_reason(env.encode([answer], "cpu")[0].tolist(), allowed)

            choices = [select_wrong(a, gold_answers[r], fallback[r],
                                    lambda answer, w=w, n=n: target_reason(answer, w, n))
                       for a, w, n, r in zip(answers_sel, written, remaining, rows.tolist())]
            wrong = [choice["answer"] for choice in choices]
            has_wrong = [w is not None for w in wrong]
            # Inactive rows use the gold event only as a tensor placeholder;
            # their wrong direction is explicitly zero and never scored.
            target_wrong = env.encode([w if valid else gold_answers[r]
                                       for w, valid, r in zip(wrong, has_wrong, rows.tolist())], device)
            wrong_mask = torch.tensor(has_wrong, device=device)
            wrong_codec_symbols = target_wrong.cpu().tolist()
            with torch.no_grad():
                pw0 = critic.log_prob(h0, target_wrong).exp().cpu()
            z = torch.cat([pl, prefix], 1).clone().requires_grad_(True)
            h = critic(z, key_valid)[:, plen + t]
            grad = torch.autograd.grad(critic.log_prob(h, target[rows]).exp().sum(), z, retain_graph=True)[0]
            grad_wrong = torch.autograd.grad(critic.log_prob(h, target_wrong).exp().sum(), z)[0]
            directions = {"grad": grad[:, plen + t], "wrong": grad_wrong[:, plen + t] * wrong_mask[:, None],
                          # Undo the sampled noise: back toward the mean.
                          "mean": base.means[rows, t] - prefix[:, t]}
            for r in range(args.random_dirs):
                directions[f"rand{r}"] = torch.randn(len(rows), k, device=device, generator=g)
            oracle = torch.tensor(on_gold, device=device)
            if prototypes is not None and bool(oracle.any()):
                nxt = torch.tensor([gold_tokens[r][t] if ok else 0 for ok, r in zip(oracle.tolist(), rows.tolist())],
                                   device=device)
                directions["oracle"] = prototypes[nxt] - prefix[:, t].float()

            def hits(answers_rows, wanted):
                return torch.tensor([sum(a is not None and a == w for a in ans) / c for ans, w in zip(answers_rows, wanted)])

            w0 = hits(answers0, wrong)
            wrong_selection_reach = hits(answers_sel, wrong)
            for eps in [float(x) for x in args.eps.split(",")]:
                for name, d in directions.items():
                    norm = d.norm(dim=-1, keepdim=True)
                    u = d / norm.clamp(min=1e-12)
                    # The mean control removes eps of the sampled noise.
                    step = eps * d if name == "mean" else eps * k ** 0.5 * scale * u
                    r1, answers1, p1, h1, token1 = reach(prefix[:, t] + step)
                    with torch.no_grad():
                        pw1 = critic.log_prob(h1, target_wrong).exp().cpu()
                    w1 = hits(answers1, wrong)
                    direction_norms = norm[:, 0].detach().cpu().tolist()
                    step_norms = step.norm(dim=-1).detach().cpu().tolist()
                    for i, row in enumerate(rows.tolist()):
                        if name == "oracle" and not bool(oracle[i]) or name == "wrong" and not has_wrong[i]:
                            continue
                        records.append({"prompt": row, "role": role, "t": t, "eps": eps, "dir": name,
                                        "recoverable": recoverable[i], "base_reach": float(base_reach[i]),
                                        "d_reach": float(r1[i] - r0[i]), "d_reach_wrong": float(w1[i] - w0[i]),
                                        "d_p": float(p1[i] - p0[i]),
                                        "selection_gold_reach": float(base_reach[i]),
                                        "measurement_gold_reach": float(r0[i]),
                                        "intervention_gold_reach": float(r1[i]),
                                        "selected_wrong": wrong[i], "wrong_selection": choices[i],
                                        "wrong_codec_symbols": wrong_codec_symbols[i] if has_wrong[i] else None,
                                        "wrong_selection_reach": float(wrong_selection_reach[i]) if has_wrong[i] else None,
                                        "wrong_baseline_reach": float(w0[i]) if has_wrong[i] else None,
                                        "wrong_intervention_reach": float(w1[i]) if has_wrong[i] else None,
                                        "p_gold_base": float(p0[i]), "p_gold_intervention": float(p1[i]),
                                        "p_wrong_base": float(pw0[i]) if has_wrong[i] else None,
                                        "p_wrong_intervention": float(pw1[i]) if has_wrong[i] else None,
                                        "d_p_wrong": float(pw1[i] - pw0[i]) if has_wrong[i] else None,
                                        "direction_norm": direction_norms[i],
                                        "zero_direction": direction_norms[i] == 0,
                                        "step_norm": step_norms[i], "remaining_answer_steps": remaining[i],
                                        "fixed_tokens": written[i], "base_token": int(token0[i]),
                                        "intervention_token": int(token1[i]),
                                        "current_token_changed": bool(token0[i] != token1[i]),
                                        "continuation_answer_changed_fraction": sum(a != b for a, b in
                                            zip(answers0[i], answers1[i])) / c})
    return summarize(records, env.think_roles, env.roles), records


def summarize(records: list[dict], think_roles, roles) -> dict:
    """Pass needs, on ``think_roles`` over all prefixes and over unreached
    recoverable ones: the gradient direction raises a*'s reach
    (cluster-bootstrap lower bound > 0), beats the random directions and the
    wrong-answer direction by > 2 cluster SEs, the wrong-answer direction
    raises a''s reach (lower bound > 0), and C's predicted change ranks the
    measured change within prefixes (lower bound > 0). The oracle direction
    is reported against the gradient where it exists. Every role is
    reported."""
    out = {}

    def subset_stats(rows):
        by = {}
        for r in rows:
            by.setdefault((r["prompt"], r["role"], r["t"], r["eps"]), {}).setdefault(r["dir"], []).append(r)
        keys = [k for k, v in by.items() if "grad" in v and any(d.startswith("rand") for d in v)]
        if len(keys) < 8:
            return {"n": len(keys), "pass": False}
        grad = torch.tensor([by[k]["grad"][0]["d_reach"] for k in keys])
        rand = torch.tensor([sum(by[k][d][0]["d_reach"] for d in by[k] if d.startswith("rand"))
                             / sum(d.startswith("rand") for d in by[k]) for k in keys])
        # Prefixes with no usable wrong answer (none produced, none in the
        # module) have no wrong direction; its criteria use the rest.
        keyed = [k for k in keys if "wrong" in by[k]]
        if len(keyed) < 8:
            return {"n": len(keys), "wrong_n": len(keyed), "pass": False}
        wrong = torch.tensor([by[k]["grad"][0]["d_reach"] - by[k]["wrong"][0]["d_reach"] for k in keyed])
        wrong_own = torch.tensor([by[k]["wrong"][0]["d_reach_wrong"] for k in keyed])
        wrong_prompts = torch.tensor([k[0] for k in keyed])
        mean_dir = torch.tensor([by[k]["mean"][0]["d_reach"] for k in keys if "mean" in by[k]])
        prompts = torch.tensor([k[0] for k in keys])

        def clustered(x, p=prompts):
            per = torch.stack([x[p == q].mean() for q in p.unique()])
            return float(per.mean()), float(per.std() / len(per) ** 0.5) if len(per) > 1 else float("inf")

        gain, gain_lb = float(grad.mean()), mean_lower(grad, prompts)
        wrong_own_lb = mean_lower(wrong_own, wrong_prompts)
        vs_rand, se_rand = clustered(grad - rand)
        vs_wrong, se_wrong = clustered(wrong, wrong_prompts)
        # Strata where every direction measured the same change carry no
        # ranking information (and would rank by record order).
        varied = [k for k in keys if len({r["d_reach"] for d in by[k].values() for r in d}) > 1]
        if len(varied) < 8:
            return {"n": len(keys), "ranked_n": len(varied), "pass": False}
        flat = [r for k in varied for d in by[k].values() for r in d]
        dp = torch.tensor([r["d_p"] for r in flat])
        dr = torch.tensor([r["d_reach"] for r in flat])
        index = {k: i for i, k in enumerate(varied)}
        strata = torch.tensor([index[(r["prompt"], r["role"], r["t"], r["eps"])] for r in flat])
        cluster = torch.tensor([r["prompt"] for r in flat])
        rho = spearman(dp, dr, strata)
        rho_lb = spearman_lower(dp, dr, strata, cluster)
        stats = {"n": len(keys), "wrong_n": len(keyed), "ranked_n": len(varied), "prompts": int(prompts.unique().numel()), "grad_gain": gain,
                 "grad_gain_lower95": gain_lb, "vs_random": vs_rand, "vs_random_se": se_rand,
                 "vs_wrong": vs_wrong, "vs_wrong_se": se_wrong, "wrong_dir_own_gain": float(wrong_own.mean()),
                 "wrong_dir_own_gain_lower95": wrong_own_lb,
                 "mean_dir_gain": float(mean_dir.mean()) if len(mean_dir) else float("nan"),
                 "spearman_within": rho, "spearman_within_lower95": rho_lb,
                 "pass": gain_lb > 0 and vs_rand > 2 * se_rand and vs_wrong > 2 * se_wrong and wrong_own_lb > 0
                 and rho_lb > 0}
        with_oracle = [k for k in keys if "oracle" in by[k]]
        if with_oracle:
            diff = torch.tensor([by[k]["grad"][0]["d_reach"] - by[k]["oracle"][0]["d_reach"] for k in with_oracle])
            stats["oracle_gain"] = float(torch.tensor([by[k]["oracle"][0]["d_reach"] for k in with_oracle]).mean())
            stats["vs_oracle"], stats["vs_oracle_se"] = clustered(diff, torch.tensor([k[0] for k in with_oracle]))
            stats["oracle_n"] = len(with_oracle)
        return stats

    for subset, pick in (("all", lambda r: True), ("unreached", lambda r: r["base_reach"] == 0 and r["recoverable"])):
        out[subset] = subset_stats([r for r in records if r["role"] in think_roles and pick(r)])
        for role in roles:
            out[f"{subset}/{role}"] = subset_stats([r for r in records if r["role"] == role and pick(r)])
    out["pass"] = out["all"]["pass"] and out["unreached"]["pass"]
    return out


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the gate runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    pre = load_pretrained(args.pretrain, device, arm="latent")
    model, env = pre.model, pre.env
    model.eval().requires_grad_(False)
    decoder, dec_digest = load_grader(args.decoder, model, device)
    max_branch = args.max_branch or env.default_max_branch
    contract = {"stage": "gate", **env.contract(), "config": pre.contract["config"],
                "parents": {"pretrain": pre.digest, "decoder": dec_digest}, "codec": env.codec.name,
                "gate": {k: getattr(args, k) for k in ("scale", "steps", "prompts", "group", "lr", "warmup", "hidden",
                                                       "eval_prompts", "continuations", "eps", "random_dirs", "seed")}
                | {"max_branch": max_branch, "record_schema": "directional_named_events/v2"}}
    run = Run(args.run_dir, contract, args.tensorboard)
    torch.manual_seed(args.seed)
    critic = Critic.from_latent(model, args.hidden, env.codec).train()
    opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, args.steps, args.warmup))
    data = torch.Generator(device=device).manual_seed(args.seed + 1)
    step = 0
    state = run.resume()
    if state is not None:
        critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        set_rng_state(state["rng"], data)
        step = state["step"]
    held = env.panel(args.eval_prompts, args.seed + 5, device)

    def loss_fn(z, key_valid, scored, reached):
        with torch.autocast("cuda", torch.bfloat16):
            return critic_loss(critic, z, key_valid, scored, reached)

    compiled = torch.compile(loss_fn, dynamic=True)
    sums: dict[str, float] = {}
    while step < args.steps:
        prompts = env.sample(args.prompts, data)
        branch = int(torch.randint(0, max_branch, (1,), device=device, generator=data))
        # The policy runs in fp32 with TF32 matmuls here (RL's actor runs IEEE
        # fp32, rl.ACTOR_PRECISION); only the critic's own fit uses bf16.
        with torch.no_grad():
            ro: Rollout = env.rollout(model, decoder, prompts, noise_scale=args.scale, generator=data,
                                      group=args.group, branch_at=branch)
        reached = env.reached(ro)
        loss = compiled(*ro.sequence(), reached)  # fresh data: this is the held-out fit before the step
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        group_mean = ro.rewards.view(-1, args.group).mean(1)
        for key, v in {"fresh_ce": float(loss), "reach": float(ro.rewards.mean()),
                       "null_answer": sum(a is None for a in ro.answers) / len(ro.answers),
                       "mixed_groups": float(((group_mean > 0) & (group_mean < 1)).float().mean()),
                       "signal": float((group_mean * (1 - group_mean)).mean())}.items():
            sums[key] = sums.get(key, 0.0) + v
        if step % args.log_every == 0:
            run.log(step, {k: v / args.log_every for k, v in sums.items()} | {"lr": sched.get_last_lr()[0]})
            sums = {}
        if step % args.eval_every == 0 or step == args.steps:
            critic.eval()
            values = calibration(env, model, decoder, critic, held, args.scale, args.continuations, args.seed + 6)
            critic.train()
            run.log(step, values, "eval")
            print(f"eval {step}: " + json.dumps({k: round(v, 4) for k, v in values.items()}), flush=True)
            run.save({"critic": critic.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "rng": rng_state(data), "step": step})
    critic.eval()
    summary, records = directional(env, model, decoder, critic, held, args.scale, args)
    (run.dir / "gate.json").write_text(json.dumps(summary, indent=2))
    with open(run.dir / "gate_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print("gate: " + json.dumps(summary), flush=True)
    digest = run.save({"critic": critic.state_dict(), "hidden": args.hidden, "codec": env.codec.name, "step": step,
                       "gate": summary}, "final.pt")
    print(f"final.pt sha256 {digest}", flush=True)
    run.close()


if __name__ == "__main__":
    main()
