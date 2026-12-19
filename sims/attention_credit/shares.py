"""Who moves the score weights: per-group gradient shares of W_q and W_k.

    python -m sims.attention_credit.shares --steps-after 600 [--qk-norm] [--out FILE]

Trains one model through the lock (vanilla AdamW, the sweep's lock config),
then releases it under the exact gradient. At checkpoints it splits the exact
score gradient dL/ds (B, H, Q, T) by query task and, for retrieval rows, by key
class (answer, decoy, the locked last position, the rest), backpropagates
each part to W_q and W_k, and reports, over a set of fresh batches:

* ``share``: <G_part, G> / |G|^2 for the batch gradient G (parts sum to 1),
* ``norm``: |G_part| / |G|,
* ``consistency``: |mean of G_part| / mean |G_part| over the batches; 1 is a
  term that points the same way every batch (moves at lr * t under Adam), about
  1/sqrt(n) is noise,
* ``dir_snr``: mean / std over batches of the total gradient projected on the
  part's mean direction, the step a per-direction noise normaliser would take,
  against ``elem_snr_on_u``, the per-element |mean| / std that Adam's
  normaliser sees, averaged over that direction's elements,
* ``adam``: <mean G_part, Adam's update direction m / sqrt(v)>, normalised by
  |mean G_part| * |update|: whether the optimizer's actual step carries the part.

Optimizer Facts (CLAUDE.md): a part moves the weights by its share and its
consistency, not its size.
"""

from __future__ import annotations

import argparse
import json

import torch

from .credit import PRESETS
from .model import CreditSim, ModelConfig, credit_loss, lock_loss
from .optim import build_optimizer, polar
from .task import TASKS, TaskConfig, TaskSampler
from .train import TrainConfig, lr_at

TASK = dict(n_cues=64, context_len=512, decoys=True, decoy_match=0.5, local_shortcut=0.5, filler_vocab=64)


def parts(batch, scores_grad: torch.Tensor) -> dict[str, torch.Tensor]:
    """The exact score gradient split into disjoint masks that sum to it."""
    B, H, Q, T = scores_grad.shape
    task = batch.task
    out = {}
    for name in ("local", "average"):
        on = (task == TASKS.index(name)).view(1, 1, Q, 1)
        out[name] = scores_grad * on
    ret = (task == TASKS.index("retrieve")).view(1, 1, Q, 1)
    answer = batch.relevant[:, None] & ret
    decoy = batch.decoy[:, None] & ret & ~answer
    last = torch.zeros(T, dtype=torch.bool, device=scores_grad.device)
    last[-1] = True
    last = last.view(1, 1, 1, T) & ret & ~answer & ~decoy
    rest = ret & ~answer & ~decoy & ~last
    for name, mask in (("ret_answer", answer), ("ret_decoy", decoy), ("ret_last", last), ("ret_rest", rest)):
        out[name] = scores_grad * mask
    return out


def window_steps(totals: list[torch.Tensor], u: torch.Tensor, shapes, windows) -> dict:
    """For a window of W consecutive batch gradients (what a momentum of
    1 - 1/W averages): the cosine between u and the averaged gradient, and
    between u and Muon's polar step of it (per matrix). A direction that is
    consistent across batches gains share in the average as W grows; the polar
    step then gives a dominant direction a full-size singular value."""
    out = {}
    for W in windows:
        if W > len(totals):
            continue
        cos_mean, cos_polar = [], []
        for start in range(0, len(totals) - W + 1, W):
            m = torch.stack(totals[start:start + W]).mean(0)
            pieces, offset = [], 0
            for shape in shapes:
                n = shape.numel()
                pieces.append(polar(m[offset:offset + n].view(shape)).flatten())
                offset += n
            step = torch.cat(pieces)
            cos_mean.append((m @ u / m.norm()).item())
            cos_polar.append((step @ u / step.norm()).item())
        out[W] = {"cos_mean": sum(cos_mean) / len(cos_mean), "cos_polar": sum(cos_polar) / len(cos_polar)}
    return out


def measure(model, sampler, opt, gens, n_batches: int, batch_size: int, windows=()) -> dict:
    wq, wk = model.wq.weight, model.wk.weight
    per = {}
    totals = []
    for _ in range(n_batches):
        batch = sampler.sample(batch_size, gens)
        loss, fwd, _ = credit_loss(model, batch, PRESETS["vanilla"])
        fwd.scores.retain_grad()
        model.zero_grad()
        loss.backward(retain_graph=True)
        G = torch.cat([wq.grad.flatten(), wk.grad.flatten()])
        totals.append(G)
        for name, part in parts(batch, fwd.scores.grad).items():
            gq, gk = torch.autograd.grad(fwd.scores, [wq, wk], part, retain_graph=True)
            g = torch.cat([gq.flatten(), gk.flatten()])
            per.setdefault(name, []).append((g, (g @ G / G.square().sum()).item(), (g.norm() / G.norm()).item()))
        model.zero_grad()
    state = [next(o.state[p] for o in opt.opts if p in o.state) for p in (wq, wk)]
    upd = None
    if all("exp_avg_sq" in s for s in state):  # AdamW; Muon has no per-element normaliser
        upd = torch.cat([(s["exp_avg"] / (s["exp_avg_sq"].sqrt() + 1e-8)).flatten() for s in state])
    out = {}
    for name, rows in per.items():
        gs = torch.stack([r[0] for r in rows])
        mean = gs.mean(0)
        row = {
            "share": sum(r[1] for r in rows) / len(rows),
            "norm": sum(r[2] for r in rows) / len(rows),
            "consistency": (mean.norm() / gs.norm(dim=1).mean()).item(),
        }
        # Along the part's own mean direction u: the total batch gradient's
        # signal-to-noise (what a per-direction normaliser would see), against
        # the per-element view Adam takes (mean over elements of |mean| / std).
        u = mean / mean.norm().clamp_min(1e-30)
        proj = torch.stack(totals) @ u
        row["dir_snr"] = (proj.mean() / proj.std().clamp_min(1e-30)).item()
        # The same with each head's scale directions removed: scaling head h's
        # W_q rows (or W_k rows) by 1 + eps scales its scores, so the block's
        # own weights span the head's temperature.
        H = model.cfg.n_heads
        scale_dirs = []
        for w, offset in ((wq, 0), (wk, wq.numel())):
            blocks = w.detach().reshape(H, -1)
            for h in range(H):
                d = torch.zeros_like(u)
                d[offset + h * blocks.shape[1]: offset + (h + 1) * blocks.shape[1]] = blocks[h]
                scale_dirs.append(d / d.norm())
        basis = torch.linalg.qr(torch.stack(scale_dirs, 1)).Q
        u_perp = u - basis @ (basis.T @ u)
        row["scale_frac"] = (1 - u_perp.square().sum()).item()
        u_perp = u_perp / u_perp.norm().clamp_min(1e-30)
        proj = torch.stack(totals) @ u_perp
        row["dir_snr_perp"] = (proj.mean() / proj.std().clamp_min(1e-30)).item()
        tot = torch.stack(totals)
        row["elem_snr_on_u"] = ((tot.mean(0).abs() / tot.std(0).clamp_min(1e-30)) * u.abs()).sum().item() / u.abs().sum().item()
        if upd is not None:
            row["adam"] = (mean @ upd / (mean.norm() * upd.norm()).clamp_min(1e-30)).item()
        if windows and name == "ret_answer":
            row["windows"] = window_steps(totals, u, (wq.shape, wk.shape), windows)
        out[name] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lock-steps", type=int, default=400)
    p.add_argument("--steps-after", type=int, default=600)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--optimizer", default="adamw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--windows", type=int, nargs="*", default=[], help="window lengths for window_steps (ret_answer)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = TaskConfig(**TASK)
    sampler = TaskSampler(cfg)
    model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len,
                      ModelConfig(train_embeddings=False, qk_norm=args.qk_norm), sampler.vocab.sibling_pairs(), (args.seed,))
    train = TrainConfig(steps=args.lock_steps + args.steps_after, lock_steps=args.lock_steps, lock_target="last")
    opt = build_optimizer(model, args.optimizer, train.lr, train.weight_decay)
    gen = torch.Generator().manual_seed(args.seed)
    probe_gen = torch.Generator().manual_seed(10_000 + args.seed)
    records = []
    for step in range(train.steps + 1):
        if step >= args.lock_steps and (step - args.lock_steps) % args.every == 0:
            rec = {"step": step, "parts": measure(model, sampler, opt, probe_gen, args.batches, train.batch_size, args.windows)}
            records.append(rec)
            print(json.dumps(rec), flush=True)
        if step == train.steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, train)
        batch = sampler.sample(train.batch_size, gen)
        loss, fwd, _ = credit_loss(model, batch, PRESETS["vanilla"])
        if step < args.lock_steps:
            loss = loss + lock_loss(fwd, batch, "last", train.lock_mass)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(records, f)


if __name__ == "__main__":
    main()
