"""Does unweighted advantage evidence carry the answer at a locked state?

    python -m sims.attention_credit.evidence [--qk-norm] [--optimizer muon] [--batches 64]

Trains the shares.py lock, then measures, per head, the bilinear evidence

    Z = sum over rows i and keys j of A_ij x_qi x_kj^T     (d x d per head)

where A_ij = (v_j - read_i) . dL/dread_i is key j's first-order advantage, with
no attention weight. Under the model's own predictive A_ij has mean zero
exactly (dL/dlogits = p - e_y), so Z is zero-mean wherever the model is
calibrated and only miscalibration or real evidence gives it a mean. That is
the statistic an evidence-gated update would test.

Z is split by part as in shares.py (answer, decoy, last, rest, local, average).
Over fresh batches the script reports, for each part's mean direction u:

* ``t``: mean / standard error of the total Z projected on u, the statistic a
  sequential test would accumulate (it grows like sqrt(batches) for a real
  signal),
* ``cos_total``: the cosine between u and the mean of the total Z, i.e. whether
  the evidence's dominant direction is that part,

and the t-statistics of the total Z's top singular directions, with each
direction's cosine against every part.
"""

from __future__ import annotations

import argparse
import json

import torch

from .credit import PRESETS
from .model import CreditSim, ModelConfig, credit_loss, lock_loss
from .optim import build_optimizer
from .shares import TASK, parts
from .task import TaskConfig, TaskSampler
from .train import TrainConfig, lr_at


def evidence(model, batch, centre: bool = False, orth: bool = False) -> dict[str, torch.Tensor]:
    """Each part's Z for one batch, (H, d, d) per part. ``centre`` subtracts
    each row's mean advantage over its keys, which removes the component every
    key shares (the read's own miscalibration, v_bar . g). ``orth`` also
    projects each row's centred advantage off the row's centred scores, as
    credit_orth does, so the evidence cannot change the head's temperature."""
    loss, fwd, _ = credit_loss(model, batch, PRESETS["vanilla"])
    fwd.heads.retain_grad()
    model.zero_grad()
    loss.backward()
    g = fwd.heads.grad  # (B, H, Q, dh)
    adv = torch.einsum("bhtd,bhqd->bhqt", fwd.v.detach(), g) - (fwd.heads.detach() * g).sum(-1, keepdim=True)
    if centre or orth:
        adv = adv - adv.mean(-1, keepdim=True)
    if orth:
        sc = fwd.scores.detach()
        sc = sc - sc.mean(-1, keepdim=True)
        adv = adv - (adv * sc).sum(-1, keepdim=True) / sc.square().sum(-1, keepdim=True).clamp_min(1e-30) * sc
    out = {}
    for name, part in parts(batch, adv).items():
        out[name] = torch.einsum("bhqt,bqn,btm->hnm", part, fwd.qin.detach(), fwd.kin.detach())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lock-steps", type=int, default=400)
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--qk-norm", action="store_true")
    p.add_argument("--optimizer", default="adamw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--centre", action="store_true", help="subtract each row's mean key advantage")
    p.add_argument("--orth", action="store_true", help="also project each row's advantage off its centred scores")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = TaskConfig(**TASK)
    sampler = TaskSampler(cfg)
    model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len,
                      ModelConfig(train_embeddings=False, qk_norm=args.qk_norm), sampler.vocab.sibling_pairs(), (args.seed,))
    train = TrainConfig(steps=args.lock_steps * 3, lock_steps=args.lock_steps, lock_target="last")
    opt = build_optimizer(model, args.optimizer, train.lr, train.weight_decay)
    gen = torch.Generator().manual_seed(args.seed)
    for step in range(args.lock_steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, train)
        batch = sampler.sample(train.batch_size, gen)
        loss, fwd, _ = credit_loss(model, batch, PRESETS["vanilla"])
        loss = loss + lock_loss(fwd, batch, "last", train.lock_mass)
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe_gen = torch.Generator().manual_seed(10_000 + args.seed)
    per: dict[str, list[torch.Tensor]] = {}
    for _ in range(args.batches):
        for name, z in evidence(model, sampler.sample(train.batch_size, probe_gen), args.centre, args.orth).items():
            per.setdefault(name, []).append(z.flatten(1))  # (H, d*d)
    stacks = {k: torch.stack(v) for k, v in per.items()}  # (n, H, d*d)
    total = sum(stacks.values())
    n = total.shape[0]
    H = total.shape[1]
    report = {"parts": {}, "top": []}
    for name, zs in stacks.items():
        rows = []
        for h in range(H):
            u = zs[:, h].mean(0)
            u = u / u.norm().clamp_min(1e-30)
            proj = total[:, h] @ u
            t = (proj.mean() / (proj.std() / n**0.5).clamp_min(1e-30)).item()
            m = total[:, h].mean(0)
            rows.append({"t": round(t, 2), "cos_total": round((m @ u / m.norm()).item(), 3),
                         "part_norm_frac": round((zs[:, h].norm(dim=1) / total[:, h].norm(dim=1)).mean().item(), 3)})
        report["parts"][name] = rows
    for h in range(H):
        m = total[:, h].mean(0).view(int(total.shape[-1] ** 0.5), -1)
        U, S, Vh = torch.linalg.svd(m)
        heads = []
        for r in range(4):
            d = torch.outer(U[:, r], Vh[r]).flatten()
            proj = total[:, h] @ d
            t = (proj.mean() / (proj.std() / n**0.5)).item()
            cos = {}
            for name, zs in stacks.items():
                pm = zs[:, h].mean(0)
                cos[name] = round((pm @ d / pm.norm().clamp_min(1e-30)).item(), 3)
            heads.append({"t": round(t, 2), "cos": cos})
        report["top"].append(heads)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
