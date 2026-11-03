"""FM6: confirm FM5's signed slot 1 tables on fresh prompts, and read the first deployable shift: a signed linear head on
the row's own slot 1 state (CUDA; queue through mlq).

Frozen K = 100 policy. The head is ridge regression of each row's a y on [h, 1] at slot 1, a's sign kept, so at first
order it estimates E[a y | h], the signed mean the trig-path flow reduces to. It is fit from sufficient statistics,
cross-fit by fold like the tables, with its ridge chosen inside the fit folds by held-out alignment, sum(a y . W x) over
the norm of W x: the first-order gain at fixed norm. At read time it shifts each row's slot 1 draw by W x scaled so its RMS
over fit rows is 8, from the state the rollout produced, so it costs one 513 x 64 product per row and no backbone call. Its null is the same fit
on weights permuted within groups.
Reading rule: NOTES.md 2026-11-02."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .diagnostic_events import DiagnosticEvents
from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .maxrl import maxrl_coefficients
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .thought_early_transfer import FOLDS, corrected, cross_fit_panel, in_q_mid, independent_ratio
from .thought_signal_budget import PROMPTS, module_table, neighbour_table, normalized, positive_scale, to_norm, weighted_sum
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK, thought_map
from .tl1_probe import permuted

SCHEMA = "latent_thought_slot_one_head/v1"
SEED_DOMAIN = 0x7F6 << 40
GROUPS = ROWS // GROUP
SLOT = 1
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # times the mean feature variance
PRIMARY = ("signed_module", "signed_neighbour", "head")
READ_NORM = 8.0  # 100% of the noise's energy in the slot


def at_slot(table: torch.Tensor) -> torch.Tensor:
    """(P, 1, k): the whole (P, K, k) shift with this on SLOT and zero elsewhere."""
    out = torch.zeros(table.shape[0], THINK, table.shape[-1], dtype=table.dtype, device=table.device)
    out[:, SLOT] = table[:, 0]
    return out


def features(h: torch.Tensor) -> torch.Tensor:
    """(R, H) states: (R, H + 1) in double, with a constant."""
    return torch.cat([h.double(), torch.ones(h.shape[0], 1, dtype=torch.float64, device=h.device)], 1)


def ridge(xtx: torch.Tensor, xty: torch.Tensor, lam: float) -> torch.Tensor:
    """(H+1, H+1), (H+1, k): W minimizing ||Y - X W||^2 + lam s ||W without its constant row||^2, s the mean variance."""
    eye = torch.eye(len(xtx), dtype=xtx.dtype, device=xtx.device)
    eye[-1, -1] = 0
    return torch.linalg.solve(xtx + lam * float(xtx.diagonal()[:-1].mean()) * eye, xty)


def alignment(w: torch.Tensor, xtx: torch.Tensor, xty: torch.Tensor) -> float:
    """sum over rows of y . (x W) over sqrt(sum ||x W||^2), from held-out statistics: first-order gain at unit norm."""
    return float((w * xty).sum() / (w * (xtx @ w)).sum().clamp(min=1e-300).sqrt())


def chosen_head(xtx: list, xty: list, folds: list[int], norm: float = 1.0) -> tuple[torch.Tensor, float, float]:
    """Head fit on folds, ridge chosen by leave-one-fold-out alignment inside them, scaled so its shift's RMS over the
    fit rows is ``norm``: the shift alignment scores. (W, lambda, its held-out alignment)."""
    best = None
    for lam in LAMBDAS:
        score = sum(alignment(ridge(sum(xtx[g] for g in folds if g != held), sum(xty[g] for g in folds if g != held), lam), xtx[held], xty[held]) for held in folds)
        if best is None or score > best[1]:
            best = (lam, score)
    whole = sum(xtx[g] for g in folds)
    w = ridge(whole, sum(xty[g] for g in folds), best[0])
    rms = float(((w * (whole @ w)).sum() / whole[-1, -1]).sqrt())
    return w * norm / rms, best[0], best[1] / len(folds)


def head_map(w: torch.Tensor, states: list):
    """A ``noise_map``: on SLOT, each row's draw shifted by its own x W; ``states`` holds the state ``std`` saw."""
    slot = [0]

    def noise(kind, mu, scale, eps):
        if kind != "thought":
            return mu + scale * eps
        s = slot[0]
        slot[0] += 1
        if s != SLOT:
            return mu + scale * eps
        return mu + scale * ((features(states[-1]) @ w).float() + eps)
    return noise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=28000)
    ap.add_argument("--chunks", type=int, default=240)
    ap.add_argument("--read-chunks", type=int, default=32)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM6 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM6 slot 1 signed tables and linear head, frozen a100; no training curve. NOTES.md 2026-11-02.")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    first = args.start * 64
    if args.start < contract["prefix"]["size"] // 64 + iteration or first + args.chunks * PROMPTS > len(plan.indices):
        raise SystemExit("--start reaches seen batches, or the plan is too short")

    class Recording:
        """The ``std`` that keeps SLOT's own state, copied out of the static graph's buffer."""

        def __init__(self):
            self.calls, self.state = 0, None

        def __call__(self, h):
            if self.calls == SLOT:
                self.state = h.clone()
            self.calls += 1
            return std(h)

    class Watching:
        """The ``std`` that hands the head each state it is called on, before the draw it scales."""

        def __init__(self):
            self.states = []

        def __call__(self, h):
            self.states[:] = [h]
            return std(h)

    def run(prompts, seed, recording=None, noise_map=None):
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=recording or std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=noise_map)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(PROMPTS, ROWS)

    names = ("pos", "signed", *(f"null{k}" for k in range(FOLDS)), *(f"signed_null{k}" for k in range(FOLDS)))
    totals = {name: [] for name in names}
    masses, group_q, modules, h_means, wide = [], [], [], [], []
    xtx, xty, xty_null = ([None] * FOLDS for _ in range(3))
    shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            recording = Recording()
            ro, q = run(prompts, SEED_DOMAIN + c * 64, recording)
            y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()[:, :, :, SLOT:SLOT + 1]
            a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
            draws = [permuted(a.reshape(-1, GROUP), shuffle).view_as(a) for _ in range(FOLDS)]
            for name, coefficient in (("pos", a.clamp(min=0)), ("signed", a)):
                totals[name].append(weighted_sum(y, coefficient).sum(1).float().cpu())
            for k, draw in enumerate(draws):
                totals[f"null{k}"].append(weighted_sum(y, draw.clamp(min=0)).sum(1).float().cpu())
                totals[f"signed_null{k}"].append(weighted_sum(y, draw).sum(1).float().cpu())
            x = features(recording.state)
            fold = c % FOLDS
            rows_y = y.reshape(-1, y.shape[-1]).double()
            for store, coefficient in ((xty, a), (xty_null, draws[fold])):
                part = x.T @ (coefficient.reshape(-1, 1).double() * rows_y)
                store[fold] = part if store[fold] is None else store[fold] + part
            xtx[fold] = x.T @ x if xtx[fold] is None else xtx[fold] + x.T @ x
            mass = positive_scale(a).sum(1)  # a permutation within groups keeps it
            masses.append(mass.cpu())
            group_q.append(q.mean(1).cpu())
            modules.extend(prompts.modules)
            h_means.append(recording.state.float().view(PROMPTS, ROWS, 1, -1).mean(1).half().cpu())
            if c < args.read_chunks:
                wide.append({"n128": at_slot(normalized(weighted_sum(y, a.clamp(min=0)).sum(1), mass).float()), "n128_null": at_slot(normalized(weighted_sum(y, draws[0].clamp(min=0)).sum(1), mass).float())})
            events.progress("chunk", c + 1, time.perf_counter() - started, args.chunks)
        collect_seconds = time.perf_counter() - started

        labels = torch.as_tensor(np.unique(np.array(modules), return_inverse=True)[1].reshape(args.chunks, PROMPTS), device=device)
        stored = {name: torch.stack(v).to(device) for name, v in totals.items()}
        mass_all = torch.stack(masses).float().to(device)
        h_all = torch.stack(h_means).to(device)

        def fit_of(name, keep):
            return stored[name][keep].flatten(0, 1), mass_all[keep].flatten(0, 1), labels[keep].flatten(0, 1), h_all[keep].flatten(0, 1)

        heads = {}
        for fold in range(FOLDS):
            fit = [g for g in range(FOLDS) if g != fold]
            heads[fold], heads[f"null{fold}"] = chosen_head(xtx, xty, fit, READ_NORM), chosen_head(xtx, xty_null, fit, READ_NORM)
        head_report = {f"fold{fold}": {"lambda": heads[fold][1], "held_alignment": heads[fold][2], "null_lambda": heads[f"null{fold}"][1], "null_held_alignment": heads[f"null{fold}"][2]} for fold in range(FOLDS)}

        reads = {name: [] for name in ("plain", "n128", "n128_null")}
        for c in range(args.read_chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            for name in reads:
                noise_map = None if name == "plain" else thought_map(delta=to_norm(wide[c][name], READ_NORM), group=ROWS, lam=1.0)
                reads[name].append(run(prompts, SEED_DOMAIN + 2**24 + c * 64, noise_map=noise_map)[1].mean(1).cpu())
            events.progress("read", c + 1, time.perf_counter() - started, args.read_chunks)

        table_cells = [f"{cell}{suffix}" for cell in (*PRIMARY, "module", "neighbour") for suffix in ("", "_null")]
        table_reads = {name: [] for name in table_cells}
        panel = cross_fit_panel(torch.stack(group_q).double().numpy(), FOLDS, args.read_chunks * PROMPTS // FOLDS, skip=args.read_chunks)
        table_fold = []
        for b in range(args.read_chunks):
            fold, batch = b % FOLDS, b // FOLDS
            where = torch.as_tensor(panel[fold][batch * PROMPTS:(batch + 1) * PROMPTS], device=device)
            prompts = env.train.select([plan.indices[first + int(i)] for i in where])
            chunk, prompt = where // PROMPTS, where % PROMPTS
            h_read, labels_read = h_all[chunk, prompt], labels[chunk, prompt]
            keep = torch.arange(args.chunks, device=device)
            keep = keep[keep % FOLDS != fold]
            shifts = {}
            for name, suffix in (("pos", ""), (f"null{fold}", "_null")):
                total, mass, fit_labels, fit_h = fit_of(name, keep)
                shifts[f"module{suffix}"] = at_slot(module_table(total, mass, fit_labels, labels_read))
                shifts[f"neighbour{suffix}"] = at_slot(neighbour_table(h_read, fit_h, total, mass))
            for name, suffix in (("signed", ""), (f"signed_null{fold}", "_null")):
                total, mass, fit_labels, fit_h = fit_of(name, keep)
                shifts[f"signed_module{suffix}"] = at_slot(module_table(total, mass, fit_labels, labels_read))
                shifts[f"signed_neighbour{suffix}"] = at_slot(neighbour_table(h_read, fit_h, total, mass))
            for name in table_cells:
                if name.startswith("head"):
                    seen = Watching()
                    noise_map = head_map(heads[fold if name == "head" else f"null{fold}"][0], seen.states)
                    table_reads[name].append(run(prompts, SEED_DOMAIN + 2**25 + b * 64, recording=seen, noise_map=noise_map)[1].mean(1).cpu())
                    continue
                noise_map = thought_map(delta=to_norm(shifts[name].float(), READ_NORM), group=ROWS, lam=1.0)
                table_reads[name].append(run(prompts, SEED_DOMAIN + 2**25 + b * 64, noise_map=noise_map)[1].mean(1).cpu())
            table_fold.append(fold)
            events.progress("table_read", b + 1, time.perf_counter() - started, args.read_chunks)
    reads = {name: torch.cat(v).numpy() for name, v in reads.items()}
    table_reads = {name: torch.cat(v).numpy() for name, v in table_reads.items()}
    rng = np.random.default_rng(0)
    q_prompt = torch.cat(group_q).double().numpy()
    mid = in_q_mid(q_prompt[:len(reads["plain"])])
    fold_of = np.repeat(np.array(table_fold), PROMPTS)

    def table_effect(k):
        return table_reads[k] - table_reads[f"{k}_null"]

    oracle = (reads["n128"] - reads["n128_null"])[mid]
    read_order = np.concatenate([panel[b % FOLDS][(b // FOLDS) * PROMPTS:(b // FOLDS + 1) * PROMPTS] for b in range(args.read_chunks)])
    panel_modules = np.array(modules)[read_order]
    by_module = {}
    for module in sorted(set(panel_modules)):
        chosen = panel_modules == module
        by_module[str(module)] = {"prompts": int(chosen.sum()), **{cell: float(table_effect(cell)[chosen].mean()) for cell in (*PRIMARY, "module", "neighbour")}}
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "chunks": args.chunks, "slot": SLOT, "read_norm": READ_NORM, "lambdas": LAMBDAS,
               "plain": float(reads["plain"].mean()), "collect_seconds": collect_seconds, "q_mid_share": float(mid.mean()),
               "oracle_minus_null": paired(reads["n128"], reads["n128_null"], rng), "oracle_minus_null_q_mid": paired(reads["n128"][mid], reads["n128_null"][mid], rng),
               "primary_q_mid_corrected": {cell: corrected(table_reads[cell], table_reads[f"{cell}_null"], rng, len(PRIMARY)) for cell in PRIMARY},
               "primary_share_of_oracle": {cell: independent_ratio(table_effect(cell), oracle, rng, tests=len(PRIMARY)) for cell in PRIMARY},
               "head_minus_signed_module": paired(table_effect("head"), table_effect("signed_module"), rng),
               "head_minus_signed_neighbour": paired(table_effect("head"), table_effect("signed_neighbour"), rng),
               "positive_tables_q_mid": {cell: paired(table_reads[cell], table_reads[f"{cell}_null"], rng) for cell in ("module", "neighbour")},
               "by_fold": {cell: [float(table_effect(cell)[fold_of == k].mean()) for k in range(FOLDS)] for cell in PRIMARY},
               "heads": head_report, "by_module": by_module,
               "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", q=q_prompt, modules=np.array(modules), fold=fold_of, panel=read_order, **{f"read_{k}": v for k, v in reads.items()}, **{f"table_{k}": v for k, v in table_reads.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
