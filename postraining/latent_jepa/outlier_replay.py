"""Replay an RL run from its start to chosen iterations and capture each
one's update exactly (CUDA; queue it through mlq): the batch, the policy
before and after the step, and the per-action KL. Then attribute the
largest per-action KL moves.

  python -m postraining.latent_jepa.outlier_replay --out DIR --steps 697 --metrics RUN/metrics.jsonl -- <rl.py args>

``--steps`` are metrics.jsonl steps (iteration it logs as step it + 1).
``rl.main`` runs unmodified with ``--iters`` max(steps) into a fresh
run directory (the rl args' --run-dir); ``latent_terms`` is wrapped so the
iteration's update pass (the one with gradients) snapshots the actor, std
head and decoder before the step and the post-update pass after it. The
replay is exact only up to kernel nondeterminism: the reference run's
telemetry at each step (``--metrics``) is compared with the replay's.

For each captured step, DIR/step_<it>.json holds the top actions by KL
(row, column, prompt, module, question, answer, coefficient N a_i, |d mu| /
sigma) and each one's mean move split by swapping module groups between the
pre- and post-step actor: the encoder's (``rl.ENCODER_MODULES``: the prompt
latents the policy conditions on) and the predictor's (the rest), the
embedding rows of the row's prompt tokens that moved most (Adam row steps
relative to the table's median), and the predictor's input norm at the
action."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from . import rl
from .runs import Run

SCHEMA = "outlier_replay/v1"
WATCH = ("grad/encoder", "grad/trunk", "grad/thought_mean", "kl/post_update_action_max",
         "kl/post_update_action_max_column", "advantage/std")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--metrics", type=Path, required=True, help="the reference run's metrics.jsonl")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("rl_args", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    args.rl_args = args.rl_args[1:] if args.rl_args[:1] == ["--"] else args.rl_args
    if "--iters" in args.rl_args:
        ap.error("the replay sets --iters itself")
    return args


def snapshot(*modules) -> list[dict]:
    return [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in modules]


def mixed(actor, pre: dict, post: dict, from_post: tuple[str, ...]):
    """A copy of ``actor`` with the modules ``from_post`` at their post-step
    weights, the rest at the pre-step ones."""
    out = copy.deepcopy(actor)
    out.load_state_dict({k: (post if k.split(".")[0] in from_post else pre)[k] for k in pre})
    return out.eval()


@torch.no_grad()
def attribute(cap: dict, top: int) -> dict:
    ro, (old_mu, old_std) = cap["ro"], cap["old"]
    actor, std_head = cap["actor"], cap["std_head"]
    kl = cap["kl_actions"][""]  # (B, T)
    valid = cap["kl_valid"]
    kl = torch.where(valid, kl, torch.zeros_like(kl))
    order = kl.flatten().argsort(descending=True)[:top]
    rows, cols = order // kl.shape[1], order % kl.shape[1]
    pre, post = cap["actor_pre"], cap["actor_post"]
    variants = {"post": tuple(m for m in {k.split(".")[0] for k in pre}),
                "encoder_only": rl.ENCODER_MODULES,
                "predictor_only": tuple(m for m in {k.split(".")[0] for k in pre} if m not in rl.ENCODER_MODULES)}
    # The live modules have moved on since: rebuild the step's own std heads.
    std_pre, std_post = copy.deepcopy(std_head), copy.deepcopy(std_head)
    std_pre.load_state_dict(cap["std_pre"])
    std_post.load_state_dict(cap["std_post"])
    mus = {}
    for name, part in variants.items():
        model = mixed(actor, pre, post, part)
        mus[name] = rl.latent_policy(model, std_pre if name != "post" else std_post, ro, states=True)
    _, _, h_pre = rl.latent_policy(mixed(actor, pre, post, ()), std_pre, ro, states=True)
    # Embedding rows: Adam's step on each row relative to the table's median row step.
    emb = [k for k in pre if k.split(".")[0] == "embed" and pre[k].dim() == 2]
    row_step = {k: (post[k] - pre[k]).norm(dim=-1) for k in emb}
    # Over the rows that moved (a row absent from every batch so far has no Adam state to step).
    median = {k: float(v[v > 0].median()) if bool((v > 0).any()) else 0.0 for k, v in row_step.items()}
    prompts, group = ro.prompts, ro.group
    out = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        p = r // group
        entry = {"row": r, "column": c, "kl": float(kl[r, c]), "prompt": p, "module": prompts.modules[p],
                 "question": prompts.questions[p], "answer": prompts.answers[p],
                 "coefficient": float(cap["advantage"][r, c]) if cap["advantage"] is not None else None,
                 "reward": float(ro.rewards[r]), "sigma": float(old_std[r, c].mean()),
                 "predictor_state_norm": float(h_pre[r, c].norm())}
        for name, (mu, _, _) in mus.items():
            entry[f"mu_move_{name}_over_sigma"] = float(((mu[r, c] - old_mu[r, c]) / old_std[r, c]).norm())
        if ro.prompt_tokens is not None and emb:
            tokens = ro.prompt_tokens[r].unique()
            k = emb[0]
            steps = row_step[k][tokens.clamp(max=row_step[k].shape[0] - 1)]
            best = steps.argsort(descending=True)[:5]
            entry["prompt_token_row_steps_over_median"] = [
                {"token": int(tokens[i]), "ratio": float(steps[i]) / max(median[k], 1e-30)} for i in best]
        out.append(entry)
    move = {name: float((((mu - old_mu) / old_std).norm(dim=-1) * valid).sum() / valid.sum())
            for name, (mu, _, _) in mus.items()}
    emb_summary = {k: {"median_moved_row_step": median[k], "moved_rows": int((v > 0).sum()), "max_row_step": float(v.max()),
                       "max_over_median": float(v.max()) / max(median[k], 1e-30),
                       "top_rows": v.argsort(descending=True)[:10].tolist()} for k, v in row_step.items()}
    return {"top_actions": out, "mean_move_over_sigma": move, "embedding_rows": emb_summary,
            "kl_quantiles": {q: float(kl[valid].quantile(q)) for q in (0.5, 0.9, 0.99)}, "kl_max": float(kl.max())}


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    targets = set(args.steps)
    # In metrics.jsonl's units: an iteration logs as step it + 1 (``rl.main`` counts it first).
    state = {"it": 1, "pending": None}
    captures = {}
    terms = rl.latent_terms
    scalars = Run.scalars

    def wrapped(actor, std_head, critic, decoder, ro, old, target, estimator, region, *a, **kw):
        it = state["it"]
        if it in targets and torch.is_grad_enabled() and it not in captures:
            pre = snapshot(actor, std_head, decoder)
            advantage = kw.get("advantage", a[3] if len(a) > 3 else None)
            captures[it] = {"ro": ro, "old": [x.detach().clone() for x in old], "actor": actor,
                            "std_head": std_head, "actor_pre": pre[0], "std_pre": pre[1], "decoder_pre": pre[2],
                            "advantage": None if advantage is None else advantage.detach().clone()}
            state["pending"] = it
            return terms(actor, std_head, critic, decoder, ro, old, target, estimator, region, *a, **kw)
        out = terms(actor, std_head, critic, decoder, ro, old, target, estimator, region, *a, **kw)
        if state["pending"] == it and not torch.is_grad_enabled():
            post = snapshot(actor, std_head, decoder)
            captures[it] |= {"actor_post": post[0], "std_post": post[1], "decoder_post": post[2],
                             "kl_actions": {k: v.detach().clone() for k, v in out["kl_actions"].items()},
                             "kl_valid": out["kl_valid"].detach().clone()}
            state["pending"] = None
        return out

    def counted(self, step, tags, kind, *a, **kw):
        res = scalars(self, step, tags, kind, *a, **kw)
        if kind == "train":
            if step in targets:
                (args.out / f"tags_{step}.json").write_text(json.dumps(
                    {k: v for k, v in tags.items() if isinstance(v, (int, float))}, indent=1))
            state["it"] = step + 1
        return res

    rl.latent_terms, Run.scalars = wrapped, counted
    try:
        rl.main([*args.rl_args, "--iters", str(max(targets))])
    finally:
        rl.latent_terms, Run.scalars = terms, scalars
    reference = {}
    for line in args.metrics.read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") == "train" and row["step"] in targets:
            reference[row["step"]] = row
    summary = {"schema": SCHEMA, "steps": sorted(targets)}
    for it in sorted(targets):
        cap = captures.get(it)
        if cap is None or "actor_post" not in cap:
            summary[str(it)] = {"error": "not captured"}
            continue
        tags = json.loads((args.out / f"tags_{it}.json").read_text())
        result = {"replay_vs_reference": {k: [tags.get(k), reference.get(it, {}).get(k)] for k in WATCH}}
        result |= attribute(cap, args.top)
        (args.out / f"step_{it}.json").write_text(json.dumps(result, indent=1))
        summary[str(it)] = {k: result[k] for k in ("replay_vs_reference", "mean_move_over_sigma", "kl_max")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
