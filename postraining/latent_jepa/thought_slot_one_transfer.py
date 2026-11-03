"""FM5: FM4 put most of the direction's value on one thought, slot 1. Can other prompts supply it there (CUDA; queue through mlq)?

Frozen K = 100 policy, no trained head. FM4's tables' cosines and reads carried 7 slots' noise. Here tables hold only slot 1,
which lowers read variance and sharpens the cosine; it does not raise slot 1's dose. They are cross-fit as in FM4 and read on q_mid prompts of the left-out fold.
Sixteen null draws give split-half cosines a reference; 64 dims make one cosine's SD about .125.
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
from .thought_early_transfer import FAMILIES, FOLDS, corrected, cross_fit_panel, in_q_mid, independent_ratio, split_cosine
from .thought_signal_budget import PROMPTS, module_table, neighbour_table, normalized, positive_scale, slot_table, to_norm, weighted_sum
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK, thought_map
from .tl1_probe import permuted

SCHEMA = "latent_thought_slot_one_transfer/v1"
SEED_DOMAIN = 0x7F5 << 40
GROUPS = ROWS // GROUP
SLOT = 1
NULLS = 16
LOW_NORM, READ_NORM = 3.2, 8.0  # 16% and 100% of the noise's energy in the slot


def at_slot(table: torch.Tensor) -> torch.Tensor:
    """(P, 1, k): the whole (P, K, k) shift with this on SLOT and zero elsewhere."""
    out = torch.zeros(table.shape[0], THINK, table.shape[-1], dtype=table.dtype, device=table.device)
    out[:, SLOT] = table[:, 0]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=27880)
    ap.add_argument("--chunks", type=int, default=240)
    ap.add_argument("--read-chunks", type=int, default=32)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM5 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM5 slot 1 transfer, frozen a100; no training curve. NOTES.md 2026-11-02.")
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

    def run(prompts, seed, recording=None, noise_map=None):
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=recording or std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=noise_map)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(PROMPTS, ROWS)

    names = ("pos", "signed", *(f"null{k}" for k in range(NULLS)), *(f"signed_null{k}" for k in range(FOLDS)))
    totals = {name: [] for name in names}
    masses, null_masses, group_q, modules, h_means, wide = [], [], [], [], [], []
    shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            recording = Recording()
            ro, q = run(prompts, SEED_DOMAIN + c * 64, recording)
            y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()[:, :, :, SLOT:SLOT + 1]
            a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
            draws = [permuted(a.reshape(-1, GROUP), shuffle).view_as(a) for _ in range(NULLS)]
            for name, coefficient in (("pos", a.clamp(min=0)), ("signed", a)):
                totals[name].append(weighted_sum(y, coefficient).sum(1).float().cpu())
            for k, draw in enumerate(draws):
                totals[f"null{k}"].append(weighted_sum(y, draw.clamp(min=0)).sum(1).float().cpu())
                if k < FOLDS:
                    totals[f"signed_null{k}"].append(weighted_sum(y, draw).sum(1).float().cpu())
            mass = positive_scale(a).sum(1)  # a permutation within groups keeps it
            masses.append(mass.cpu())
            group_q.append(q.mean(1).cpu())
            modules.extend(prompts.modules)
            h_means.append(recording.state.float().view(PROMPTS, ROWS, 1, -1).mean(1).half().cpu())
            if c < args.read_chunks:
                wide.append({"n128": at_slot(normalized(weighted_sum(y, a.clamp(min=0)).sum(1), mass).float()), "n128_null": at_slot(normalized(weighted_sum(y, draws[0].clamp(min=0)).sum(1), mass).float()),
                             "n16": at_slot(normalized(weighted_sum(y[:, 0], a[:, 0].clamp(min=0)), positive_scale(a[:, 0])).float()), "n16_null": at_slot(normalized(weighted_sum(y[:, 0], draws[0][:, 0].clamp(min=0)), positive_scale(draws[0][:, 0])).float())})
            events.progress("chunk", c + 1, time.perf_counter() - started, args.chunks)
        collect_seconds = time.perf_counter() - started

        labels = torch.as_tensor(np.unique(np.array(modules), return_inverse=True)[1].reshape(args.chunks, PROMPTS), device=device)
        stored = {name: torch.stack(v).to(device) for name, v in totals.items()}
        mass_all = torch.stack(masses).float().to(device)
        h_all = torch.stack(h_means).to(device)

        def fit_of(name, keep):
            return stored[name][keep].flatten(0, 1), mass_all[keep].flatten(0, 1), labels[keep].flatten(0, 1), h_all[keep].flatten(0, 1)

        split = args.read_chunks
        fit_chunks = torch.arange(split, args.chunks, device=device)
        read_h, read_labels = h_all[:split].flatten(0, 1), labels[:split].flatten(0, 1)
        halves = {}
        for name in ("pos", *(f"null{k}" for k in range(NULLS))):
            one, two = (fit_of(name, fit_chunks[fit_chunks % 2 == side]) for side in (0, 1))
            halves[name] = {family: split_cosine(*tables) for family, tables in (
                ("slot", (slot_table(one[0], one[1]), slot_table(two[0], two[1]))),
                ("module", (module_table(one[0], one[1], one[2], read_labels), module_table(two[0], two[1], two[2], read_labels))),
                ("neighbour", (neighbour_table(read_h, one[3], one[0], one[1]), neighbour_table(read_h, two[3], two[0], two[1]))))}

        reads = {name: [] for name in ("plain", "n128_low", "n128_low_null", "n128", "n128_null", "n16", "n16_null")}
        for c in range(args.read_chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            for name in reads:
                source, norm = name.replace("_low", ""), LOW_NORM if "_low" in name else READ_NORM
                noise_map = None if name == "plain" else thought_map(delta=to_norm(wide[c][source], norm), group=ROWS, lam=1.0)
                reads[name].append(run(prompts, SEED_DOMAIN + 2**24 + c * 64, noise_map=noise_map)[1].mean(1).cpu())
            events.progress("read", c + 1, time.perf_counter() - started, args.read_chunks)

        table_cells = [*(f"{family}{suffix}" for family in FAMILIES for suffix in ("", "_null")), "signed_module", "signed_module_null", "signed_neighbour", "signed_neighbour_null"]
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
                shifts[f"slot{suffix}"] = at_slot(slot_table(total, mass).expand(PROMPTS, -1, -1))
                shifts[f"module{suffix}"] = at_slot(module_table(total, mass, fit_labels, labels_read))
                shifts[f"neighbour{suffix}"] = at_slot(neighbour_table(h_read, fit_h, total, mass))
            for name, suffix in (("signed", ""), (f"signed_null{fold}", "_null")):
                total, mass, fit_labels, fit_h = fit_of(name, keep)
                shifts[f"signed_module{suffix}"] = at_slot(module_table(total, mass, fit_labels, labels_read))
                shifts[f"signed_neighbour{suffix}"] = at_slot(neighbour_table(h_read, fit_h, total, mass))
            for name in table_cells:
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
    null_cosines = {f: [halves[f"null{k}"][f] for k in range(NULLS)] for f in FAMILIES}
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "chunks": args.chunks, "slot": SLOT, "low_norm": LOW_NORM, "read_norm": READ_NORM,
               "plain": float(reads["plain"].mean()), "collect_seconds": collect_seconds, "q_mid_share": float(mid.mean()),
               "minus_null": {k: paired(reads[k], reads[f"{k}_null"], rng) for k in ("n128_low", "n128", "n16")}, "minus_null_q_mid": {k: paired(reads[k][mid], reads[f"{k}_null"][mid], rng) for k in ("n128_low", "n128", "n16")},
               "minus_plain": {k: paired(v, reads["plain"], rng) for k, v in reads.items() if k != "plain"},
               "tables_q_mid_corrected": {f: corrected(table_reads[f], table_reads[f"{f}_null"], rng, len(FAMILIES)) for f in FAMILIES},
               "share_of_oracle_q_mid": {f: independent_ratio(table_effect(f), oracle, rng, tests=len(FAMILIES)) for f in FAMILIES},
               "tables_q_mid_by_fold": {f: [float(table_effect(f)[fold_of == k].mean()) for k in range(FOLDS)] for f in FAMILIES},
               "split_half_cosine": halves["pos"], "split_half_null_cosines": null_cosines, "split_half_above_all_nulls": {f: halves["pos"][f] > max(null_cosines[f]) for f in FAMILIES},
               "signed_q_mid": {f: paired(table_reads[f"signed_{f}"], table_reads[f"signed_{f}_null"], rng) for f in ("module", "neighbour")},
               "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", q=q_prompt, modules=np.array(modules), fold=fold_of, **{f"read_{k}": v for k, v in reads.items()}, **{f"table_{k}": v for k, v in table_reads.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
