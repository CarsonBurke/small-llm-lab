"""Frozen-checkpoint probe of the q critic as the actor's credit (CUDA; mlq).

The question before any ``--q-credit action_value`` run: does the trained
critic's Q(s_t, a_t) carry the action signal that would replace the row's
return G? On fresh batches of the run's own plan beyond the checkpoint's
iteration (prompts neither the actor nor the critic has seen), with the
actor, std head, decoder and critic frozen and nothing fitted on the probe's
batches, it measures:

- per-action calibration: action R^2 of Q over c (overall, thinking,
  answer), binned reliability of c and Q against G, the prompt value's
  error against the leave-one-out level;
- the expected gradients of six actor credits over the actor's and the std
  head's parameters, from K independent batches: |E g|^2, SNR, cos(E g_X,
  E g_return) and the first-order ascent E g_X . E g_return / |E g_return|^2,
  each as an unbiased U-statistic (``u_statistics``) with a delete-one-batch
  jackknife standard error. ``return`` (MaxRL's N a_i) is unbiased for the
  objective's gradient, as are ``control_variate`` and ``qprop``: their cos
  is 1 in expectation, the probe's own check;
- the head's capacity: on the frozen critic's states, a linear Q = c + u .
  eps (the critic's form) and an MLP on [h, eps], each against its own
  state-only V, refit to convergence on prompts disjoint from the held-out
  ones. A head that cannot reach positive held-out action R^2 on these
  features shows the data, not the head's width, limits the action signal.

The credits, per action t of row i, with w = N c_i and m = m_i MaxRL's
(``maxrl.py``), sigma the behavior std and eps its standardized noise:

  return            w (G - m)                       Algorithm 1
  action_value      w (Q_t - m)                     --q-credit action_value
  action_advantage  w (Q_t - c_t) = w u_t . eps_t   its zero-mean part removed
  control_variate   w (G - b_t)                     the default recipe's
  qprop             w (G - Q_t), plus w (u_t / sigma_t) . grad mu_t
                    (Stein's lemma: E_a[Q grad log pi] for Q affine in eps;
                    unbiased for any u)
  value_td          w (c_{t+1} - c_t), c after the last action := G
                    (transitions are deterministic: Q^pi(s_t, a_t) = V^pi(s_{t+1}))
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import policy as P
from .env import TextEnv, load_pretrained
from .gate import load_grader
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .runs import load_parent, sha256_file
from .sft_onepass import make_plan

SCHEMA = "q_credit_probe/v1"
CREDITS = ("return", "action_value", "action_advantage", "control_variate", "qprop", "value_td")
UNBIASED = ("return", "control_variate", "qprop")
# Rollout seeds of their own: no training iteration's stream.
PROBE_SEED_DOMAIN = 3 << 60
CRITIC_SCHEMA = "copied_actor_backbone_linear_q/v1"


def next_values(c: Tensor, valid: Tensor, returns: Tensor) -> Tensor:
    """(B, W) the critic's value after each action: c_{t+1} at the next
    valid column, the row's return ``returns`` (B,) after its last valid
    action (deterministic transitions: the final state's value is G)."""
    after = torch.cat([c[:, 1:], c.new_zeros(c.shape[0], 1)], 1)
    nxt = torch.cat([valid[:, 1:], valid.new_zeros(valid.shape[0], 1)], 1)
    last = valid & ~nxt
    return torch.where(last, returns.float()[:, None], after)


def credit_coefficients(returns: Tensor, level: Tensor, weight: Tensor, c: Tensor, q: Tensor, valid: Tensor,
                        cv: Tensor) -> dict[str, Tensor]:
    """(B, W) score coefficients of each credit (module docstring); ``cv``
    the control variate's w (G - b_t) as ``rl`` computes it. ``qprop``'s
    is its score part; its analytic part is ``qprop_analytic``'s."""
    w, g, m = weight.float()[:, None], returns.float()[:, None], level.float()[:, None]
    c, q = c.float(), q.float()
    return {"return": (w * (g - m)).expand_as(c), "action_value": w * (q - m), "action_advantage": w * (q - c),
            "control_variate": cv.float(), "qprop": w * (g - q),
            "value_td": w * (next_values(c, valid, returns) - c)}


def qprop_analytic(weight: Tensor, u: Tensor, sigma: Tensor, mu: Tensor) -> Tensor:
    """(B, W) the surrogate whose gradient is w (u / sigma) . grad mu, the
    exact E_a[Q grad log pi] of Q = c + u . eps, eps = (z - mu) / sigma, at
    the behavior policy (u and sigma detached)."""
    return (weight.float()[:, None, None] * (u / sigma).detach() * mu).sum(-1)


def gram_matrix(stack: Tensor, chunk: int = 1 << 18) -> Tensor:
    """(K, E, K, E) float64 inner products of (K, E, P) gradients, in
    column chunks (the U-statistics difference large same-batch terms)."""
    k, e, _ = stack.shape
    flat = stack.reshape(k * e, -1)
    gram = torch.zeros(k * e, k * e, dtype=torch.float64, device=stack.device)
    for i in range(0, flat.shape[1], chunk):
        part = flat[:, i:i + chunk].double()
        gram += part @ part.T
    return gram.view(k, e, k, e)


def u_statistics(gram: Tensor) -> tuple[Tensor, Tensor]:
    """From the (K, E, K, E) Gram matrix of K independent batches' gradients
    of E estimators: the (E, E) unbiased estimate of E g_X . E g_Y (the
    off-diagonal batch pairs only) and of E[g_X . g_Y] (the same batch)."""
    k = gram.shape[0]
    total = gram.sum((0, 2))
    same = torch.einsum("kxky->xy", gram)
    return (total - same) / (k * (k - 1)), same / k


def summary(dot: Tensor, second: Tensor, names: tuple[str, ...]) -> dict:
    """Each estimator's |E g|^2, E|g|^2, SNR = |E g|^2 / (E|g|^2 - |E g|^2),
    cos(E g, E g_ref) and ascent E g . E g_ref / |E g_ref|^2, the reference
    the first of ``names``. A negative |E g|^2 estimate (all noise) gives NaN cos."""
    r = 0
    out = {}
    for i, name in enumerate(names):
        mean_sq, total = float(dot[i, i]), float(second[i, i])
        denom = mean_sq * float(dot[r, r])
        out[name] = {"mean_sq": mean_sq, "second_moment": total,
                     "snr": mean_sq / (total - mean_sq) if total > mean_sq else math.inf,
                     "cos_ref": float(dot[i, r]) / math.sqrt(denom) if denom > 0 else math.nan,
                     "ascent_ref": float(dot[i, r]) / float(dot[r, r]) if float(dot[r, r]) > 0 else math.nan}
    return out


def jackknife(gram: Tensor, names: tuple[str, ...]) -> dict:
    """``summary`` with each statistic's delete-one-batch jackknife standard error."""
    k = gram.shape[0]
    point = summary(*u_statistics(gram), names)
    keep = torch.ones(k, dtype=torch.bool)
    reps = []
    for j in range(k):
        keep[j] = False
        reps.append(summary(*u_statistics(gram[keep][:, :, keep]), names))
        keep[j] = True
    for name in names:
        for stat in ("mean_sq", "snr", "cos_ref", "ascent_ref"):
            values = np.array([rep[name][stat] for rep in reps], dtype=np.float64)
            point[name][f"{stat}_se"] = float(np.sqrt((k - 1) / k * ((values - values.mean()) ** 2).sum()))
    return point


def calibration(c: Tensor, q: Tensor, g: Tensor, think: Tensor, bins: int = 10) -> dict:
    """Per-action fit of the frozen critic on the probe's valid actions:
    action R^2 = 1 - MSE(Q) / MSE(c), overall and by region, and decile
    reliability of c and Q (bin mean prediction against bin mean G)."""
    def r2(mask):
        cq, cc = (float((g[mask] - x[mask]).square().mean()) for x in (q, c))
        return {"mse_q": cq, "mse_c": cc, "action_r2": 1 - cq / cc if cc > 0 else math.nan, "actions": int(mask.sum())}

    out = {"all": r2(torch.ones_like(think)), "think": r2(think), "answer": r2(~think)}
    for name, x in (("c", c), ("q", q)):
        edges = torch.quantile(x.float(), torch.linspace(0, 1, bins + 1, dtype=torch.float32))
        index = torch.bucketize(x.float(), edges[1:-1])
        out[f"reliability_{name}"] = [{"pred": float(x[index == b].mean()), "g": float(g[index == b].mean()),
                                       "n": int((index == b).sum())} for b in range(bins) if bool((index == b).any())]
    return out


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int, out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


def head_prediction(kind: str, head: nn.Module, h: Tensor, eps: Tensor) -> Tensor:
    """A capacity head's prediction of G: ``v_linear`` / ``v_mlp`` read h
    only; ``q_linear`` is c + u . eps from Linear(h); ``q_mlp`` reads [h, eps]."""
    if kind == "q_linear":
        out = head(h)
        return out[:, 0] + (out[:, 1:] * eps).sum(-1)
    if kind == "q_mlp":
        return head(torch.cat([h, eps], -1))[:, 0]
    return head(h)[:, 0]


def fit_capacity(h: Tensor, eps: Tensor, g: Tensor, prompt: Tensor, *, seed: int, holdout: float = 0.2,
                 hidden: int = 256, steps: int = 6000, batch: int = 8192, lr: float = 1e-3, patience: int = 10,
                 eval_every: int = 100) -> dict:
    """Held-out (by prompt) MSE of the four capacity heads, each fit by Adam
    with early stopping on a validation slice of the training prompts, and
    the action R^2 of each Q head against its own V head."""
    gen = torch.Generator().manual_seed(seed)
    prompts = torch.unique(prompt)
    order = prompts[torch.randperm(len(prompts), generator=gen)]
    n_test, n_val = int(holdout * len(order)), int(holdout * len(order))
    test = torch.isin(prompt, order[:n_test].to(prompt.device))
    val = torch.isin(prompt, order[n_test:n_test + n_val].to(prompt.device))
    train = ~(test | val)
    dim, k = h.shape[1], eps.shape[1]
    heads = {"v_linear": nn.Linear(dim, 1), "q_linear": nn.Linear(dim, 1 + k), "v_mlp": MLP(dim, hidden, 1),
             "q_mlp": MLP(dim + k, hidden, 1)}
    out = {"actions": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())},
           "prompts": {"test": n_test, "val": n_val, "train": len(order) - n_test - n_val}}
    idx = train.nonzero()[:, 0]
    for kind, head in heads.items():
        torch.manual_seed(seed)
        head = head.to(h.device)
        opt = torch.optim.Adam(head.parameters(), lr=lr)
        best, best_state, waited = math.inf, None, 0
        for step in range(steps):
            pick = idx[torch.randint(len(idx), (batch,), device=h.device)]
            loss = (head_prediction(kind, head, h[pick], eps[pick]) - g[pick]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % eval_every == 0:
                with torch.no_grad():
                    v = float((head_prediction(kind, head, h[val], eps[val]) - g[val]).square().mean())
                if v < best:
                    best, best_state, waited = v, {n: t.detach().clone() for n, t in head.state_dict().items()}, 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
        head.load_state_dict(best_state)
        with torch.no_grad():
            out[kind] = {"val_mse": best, "test_mse": float(
                (head_prediction(kind, head, h[test], eps[test]) - g[test]).square().mean()), "steps": step + 1}
    for family in ("linear", "mlp"):
        out[f"action_r2_{family}"] = 1 - out[f"q_{family}"]["test_mse"] / out[f"v_{family}"]["test_mse"]
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="an RL checkpoint with a BackboneQ critic")
    ap.add_argument("--pretrain", type=Path, required=True, help="the run's --pretrain (its digest is checked)")
    ap.add_argument("--plan-prefix", type=int, help="the run's --plan-prefix")
    ap.add_argument("--plan-size", type=int, help="the run's --plan-size")
    ap.add_argument("--out", type=Path, required=True, help="a NEW directory")
    ap.add_argument("--batches", type=int, default=64, help="independent probe batches (K)")
    ap.add_argument("--capacity-batches", type=int, default=32, help="batches whose actions the heads fit")
    ap.add_argument("--offset", type=int, default=0, help="plan batches skipped past the checkpoint's iteration")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batches < 3 or not 0 < args.capacity_batches <= args.batches:
        ap.error("--batches >= 3 (the jackknife) and 0 < --capacity-batches <= --batches")
    return args


def main(argv=None):
    from .rl import latent_policy, leave_one_out_mean, policy_parameters, q_advantage, q_features, q_weights

    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the probe runs on CUDA; queue it through mlq")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: the probe writes a new directory")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    state, digest = load_parent(args.checkpoint)
    contract = state["contract"]
    if contract.get("value", {}).get("schema") != CRITIC_SCHEMA:
        raise SystemExit("the checkpoint has no own-backbone q critic")
    if contract["decoder_policy"].get("training_reward") != "E[R | z]":
        raise SystemExit("the probe's return is the exact marginal E[R | z]")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    if pre.digest != contract["parents"]["pretrain"]:
        raise SystemExit("--pretrain is not the run's parent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer, think=contract["think"]["slots"])
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=args.plan_size,
                     seed=contract["prompt_plan"]["seed"], prefix=args.plan_prefix)
    if plan.contract() != contract["prompt_plan"]:
        raise SystemExit("the plan differs from the run's (--plan-size / --plan-prefix)")
    group, prompts_per = contract["rollout"]["group"], contract["rollout"]["prompts"]
    # The run's consumed plan batches: a critic warmup's (``rl.py --q-warmup-seconds``), then one per iteration.
    start = (state["warmup"]["updates"] if "warmup" in state else 0) + state["iter"] + args.offset
    if (start + args.batches) * prompts_per > len(plan.indices):
        raise SystemExit("the plan holds too few unseen batches past the checkpoint")

    actor = pre.model.eval().requires_grad_(False)
    actor.load_state_dict(state["actor"])
    decoder, _ = load_grader(None, actor, device)
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    decoder.requires_grad_(False)
    std_head = P.ThoughtStd(actor.cfg.dim, actor.cfg.latent_dim, contract["policy"]["initial_std"]).to(device)
    std_head.load_state_dict(state["thought_std"])
    std_head.eval()
    critic = P.BackboneQ(actor).to(device)
    critic.load_state_dict(state["value"])
    critic.requires_grad_(False)
    params, _ = policy_parameters("latent", actor, decoder, bool(contract["trained"]["encoder"]), False)
    std_params = list(std_head.parameters())
    for p in std_params:
        p.requires_grad_(True)
    groups = {"actor": params, "std": std_params}

    grads = {name: torch.zeros(args.batches, len(CREDITS), sum(p.numel() for p in ps), device=device)
             for name, ps in groups.items()}
    cal = {k: [] for k in ("c", "q", "g", "think", "c0", "level", "loo")}
    cap = {k: [] for k in ("h", "eps", "g", "prompt")}
    per_batch = []
    t0 = time.perf_counter()
    for b in range(args.batches):
        it = start + b
        prompts = env.train.select(plan.indices[it * prompts_per:(it + 1) * prompts_per])
        gen = torch.Generator(device=device).manual_seed(PROBE_SEED_DOMAIN + (args.seed << 32) + it)
        lattice = env.answer_lattice(prompts, group, device)
        with torch.no_grad():
            ro = env.rollout(actor, decoder, prompts, std=std_head, generator=gen, group=group,
                             horizon=lattice.horizon)
            g = expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice)
            ro.rewards = g.float()
            mx = maxrl_coefficients(g, group)
            w, level = (group * mx.decoder).float(), mx.level.float()
            actions, _, eps, valid = ro.actions()
            with torch.autocast("cuda", torch.bfloat16):
                h = critic.states(ro)
            out = critic.head(h.float())
            c, u = out[..., 0], out[..., 1:]
            q = c + (u * eps.float()).sum(-1)
            features, plain = q_features(ro.rewards, level, c)
            cv = q_advantage(features, plain, q_weights(features, plain, valid, group, w), w)
        coefs = credit_coefficients(ro.rewards, level, w, c, q, valid, cv)
        mu, std = latent_policy(actor, std_head, ro)
        logp = P.log_prob(actions, mu, std)
        surrogates = {name: ((coefs[name].detach() * logp) * valid).sum(-1).mean() for name in CREDITS}
        surrogates["qprop"] = surrogates["qprop"] + (qprop_analytic(w, u, std.detach(), mu) * valid).sum(-1).mean()
        for e, name in enumerate(CREDITS):
            flat = torch.autograd.grad(surrogates[name], params + std_params, retain_graph=e < len(CREDITS) - 1)
            grads["actor"][b, e] = torch.cat([x.flatten() for x in flat[:len(params)]])
            grads["std"][b, e] = torch.cat([x.flatten() for x in flat[len(params):]])
        think = torch.zeros_like(valid)
        think[:, :ro.think] = True
        for key, x in (("c", c), ("q", q), ("g", ro.rewards[:, None].expand_as(c)), ("think", think)):
            cal[key].append(x[valid].float().cpu() if key != "think" else x[valid].cpu())
        cal["c0"].append(c[::group, 0].float().cpu())
        cal["level"].append(ro.rewards.view(-1, group).float().cpu())
        cal["loo"].append(leave_one_out_mean(ro.rewards, group).cpu())
        if b < args.capacity_batches:
            row = torch.arange(len(ro.rewards), device=device)[:, None].expand_as(valid)
            cap["h"].append(h.float()[valid].half())
            cap["eps"].append(eps.float()[valid].half())
            cap["g"].append(ro.rewards[:, None].expand_as(c)[valid].float())
            cap["prompt"].append((it * prompts_per + row // group)[valid])
        per_batch.append({"iter": it, "return_mean": float(ro.rewards.mean()),
                          "cos_same_batch": {name: float(F.cosine_similarity(
                              grads["actor"][b, e], grads["actor"][b, 0], dim=0)) for e, name in enumerate(CREDITS)}})
        print(f"probe batch {b + 1}/{args.batches}: return {per_batch[-1]['return_mean']:.4f}", flush=True)

    result = {"schema": SCHEMA, "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
              "checkpoint_iter": state["iter"], "plan_batches": [start, start + args.batches],
              "group": group, "prompts": prompts_per, "credits": list(CREDITS), "unbiased": list(UNBIASED),
              "seed_domain": PROBE_SEED_DOMAIN, "seed": args.seed, "sources": {
                  name: sha256_file(Path(__file__).with_name(name)) for name in (
                      "q_credit_probe.py", "rl.py", "policy.py", "env.py", "maxrl.py", "marginal.py")}}
    for name, stack in grads.items():
        gram = gram_matrix(stack).cpu()
        result[f"gradient_{name}"] = jackknife(gram, CREDITS)
        result[f"gradient_{name}"]["parameters"] = stack.shape[-1]
    cos = np.array([[r["cos_same_batch"][n] for n in CREDITS] for r in per_batch])
    result["cos_same_batch_actor"] = {n: {"mean": float(cos[:, i].mean()), "sd": float(cos[:, i].std())}
                                      for i, n in enumerate(CREDITS)}
    c, q, g, think = (torch.cat(cal[k]) for k in ("c", "q", "g", "think"))
    result["calibration"] = calibration(c, q, g, think)
    level = torch.cat(cal["level"])
    c0, loo = torch.cat(cal["c0"]), torch.cat(cal["loo"]).view(-1, group)
    mean, var = level.mean(1), level.var(1, unbiased=True)
    # Each prompt's error against its group mean, less the mean's own sampling variance.
    result["prompt_value"] = {"c0_sq_err_debiased": float(((c0 - mean).square() - var / group).mean()),
                              "loo_sq_err": float((level - loo).square().mean()),
                              "c0_row_sq_err": float((level - c0[:, None]).square().mean())}
    hc, ec, gc, pc = (torch.cat(cap[k]) for k in ("h", "eps", "g", "prompt"))
    result["capacity"] = fit_capacity(hc.float(), ec.float(), gc, pc, seed=args.seed)
    result["seconds"] = time.perf_counter() - t0
    args.out.mkdir(parents=True)
    (args.out / "probe.json").write_text(json.dumps(result, indent=2))
    with open(args.out / "batches.jsonl", "w") as f:
        for r in per_batch:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: result[k] for k in ("gradient_actor", "calibration", "prompt_value", "capacity")},
                     indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
