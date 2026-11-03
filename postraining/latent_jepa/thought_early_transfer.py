"""FM4: does FM3's early-slot concentration replicate, and how much of it can other prompts supply (CUDA; queue through mlq)?

Frozen K = 100 policy, no trained head. Shifts on one seed per chunk. First order, a shift on a fraction a of the slots
at the all-slot per-slot dose gains phi times the all-slot gain, phi the range's share of the direction's value, while
at the all-slot norm it gains phi / sqrt(a): the dose cells measure phi. Tables are mass-weighted means from other
prompts on the first slots. They are cross-fit: every collected chunk has a fold, and a table is read only on q_mid
prompts of the fold it leaves out, with that fold's permutation null. Read prompts then all carry the effect, at the same
inference, and reads carry part of the table's own variance; split-half cosines say how much of a table is signal at all.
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
from .thought_signal_budget import NEIGHBOURS, PROMPTS, READ_NORM, module_table, neighbour_table, normalized, positive_scale, slot_table, to_norm, weighted_sum
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK, thought_map
from .tl1_probe import permuted

SCHEMA = "latent_thought_early_transfer/v2"
SEED_DOMAIN = 0x7F4 << 40
GROUPS = ROWS // GROUP
EARLY = 8
RANGES = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, THINK))
FAMILIES = ("slot", "module", "neighbour")
FOLDS = 4
ALL_SLOT_DOSE = READ_NORM / THINK ** .5


def in_range(shift: torch.Tensor, first: int, last: int) -> torch.Tensor:
    """(P, K, k): the shift on slots [first, last), zero elsewhere."""
    out = torch.zeros_like(shift)
    out[:, first:last] = shift[:, first:last]
    return out


def split_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine of two tables from separate prompts over everything they hold. Near zero: the table is its noise."""
    return float(torch.nn.functional.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)))


def spearman_brown(half: float) -> float:
    """Reliability of a table from both halves, from the cosine of the halves; zero when that is not positive."""
    return 2 * half / (1 + half) if half > 0 else 0.0


def ratio_interval(top: np.ndarray, bottom: np.ndarray, rng, tests: int = 1, draws: int = 8000) -> list[float]:
    """Mean(top) / mean(bottom) with a prompt bootstrap, for paired per-prompt effects, Bonferroni-corrected over tests."""
    picks = rng.integers(0, len(top), (draws, len(top)))
    ratios = top[picks].mean(1) / bottom[picks].mean(1)
    return [float(top.mean() / bottom.mean()), *map(float, np.quantile(ratios, (.05 / tests / 2, 1 - .05 / tests / 2)))]


def early_energy_share(shift: torch.Tensor, last: int) -> torch.Tensor:
    """(P, K, k): each prompt's share of the shift's energy in the slots before last, zero for an empty shift."""
    energy = shift.double().square().sum(-1)
    return energy[:, :last].sum(1) / energy.sum(1).clamp(min=1e-300)


def same_module_share(h_read: torch.Tensor, h_fit: torch.Tensor, read_labels: torch.Tensor, fit_labels: torch.Tensor, k: int = NEIGHBOURS) -> list[float]:
    """Per slot, the share of a prompt's neighbours from its own module: near one, the neighbour table is a module table."""
    shares = []
    for s in range(h_fit.shape[1]):
        centre = h_fit[:, s].float().mean(0)
        fit = torch.nn.functional.normalize(h_fit[:, s].float() - centre, dim=-1)
        read = torch.nn.functional.normalize(h_read[:, s].float() - centre, dim=-1)
        picks = (read @ fit.T).topk(k, dim=-1).indices
        shares.append(float((fit_labels[picks] == read_labels[:, None]).float().mean()))
    return shares


def independent_ratio(top: np.ndarray, bottom: np.ndarray, rng, tests: int = 1, draws: int = 8000) -> list[float]:
    """Mean(top) / mean(bottom) for effects on separate prompts, each bootstrapped alone, Bonferroni-corrected over tests."""
    tops = top[rng.integers(0, len(top), (draws, len(top)))].mean(1)
    bottoms = bottom[rng.integers(0, len(bottom), (draws, len(bottom)))].mean(1)
    return [float(top.mean() / bottom.mean()), *map(float, np.quantile(tops / bottoms, (.05 / tests / 2, 1 - .05 / tests / 2)))]


def in_q_mid(q: np.ndarray) -> np.ndarray:
    return (q >= .01) & (q < .99)


def cross_fit_panel(q: np.ndarray, folds: int, per_fold: int, skip: int = 0) -> list[np.ndarray]:
    """(C, P) collected q: for each fold, the flat positions of its chunks' first per_fold q_mid prompts, past the first
    skip chunks, so the panel shares no prompt with what is read there."""
    chunks, prompts = q.shape
    panel = []
    for fold in range(folds):
        chosen = np.flatnonzero(in_q_mid(q).reshape(-1) & (np.repeat(np.arange(chunks) % folds, prompts) == fold) & (np.arange(chunks * prompts) >= skip * prompts))[:per_fold]
        if len(chosen) < per_fold:
            raise SystemExit(f"fold {fold} has {len(chosen)} q_mid prompts, wanted {per_fold}")
        panel.append(chosen)
    return panel


def corrected(a: np.ndarray, b: np.ndarray, rng, tests: int, draws: int = 20000) -> list[float]:
    """Paired mean and its Bonferroni-corrected percentile interval."""
    d = a.astype(np.float64) - b.astype(np.float64)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    tail = .05 / tests / 2
    return [float(d.mean()), *map(float, np.quantile(means, (tail, 1 - tail)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=27760)
    ap.add_argument("--chunks", type=int, default=240)
    ap.add_argument("--read-chunks", type=int, default=32)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM4 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM4 early-slot transfer, frozen a100; no training curve. NOTES.md 2026-11-02.")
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
        """The ``std`` that keeps the first thoughts' own states, copied out of the static graph's buffer."""

        def __init__(self):
            self.states = []

        def __call__(self, h):
            if len(self.states) < EARLY:
                self.states.append(h.clone())
            return std(h)

    def prompts_of(c):
        return env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])

    def run(prompts, seed, recording=None, noise_map=None):
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=recording or std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=noise_map)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(PROMPTS, ROWS)

    names = ("pos", "signed") + tuple(f"null{k}" for k in range(FOLDS)) + tuple(f"signed_null{k}" for k in range(FOLDS))
    totals = {name: [] for name in names}
    masses, null_masses, group_q, modules, h_means, wide = [], [[] for _ in range(FOLDS)], [], [], [], []
    shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = prompts_of(c)
            recording = Recording()
            ro, q = run(prompts, SEED_DOMAIN + c * 64, recording)
            y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()
            a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
            draws = [permuted(a.reshape(-1, GROUP), shuffle).view_as(a) for _ in range(FOLDS)]
            shuffled = draws[0]
            early_y = y[:, :, :, :EARLY]
            for name, coefficient in (("pos", a.clamp(min=0)), ("signed", a)):
                totals[name].append(weighted_sum(early_y, coefficient).sum(1).float().cpu())
            for k, draw in enumerate(draws):
                totals[f"null{k}"].append(weighted_sum(early_y, draw.clamp(min=0)).sum(1).float().cpu())
                totals[f"signed_null{k}"].append(weighted_sum(early_y, draw).sum(1).float().cpu())
                null_masses[k].append(positive_scale(draw).sum(1).cpu())
            mass, mass_null = positive_scale(a).sum(1), positive_scale(shuffled).sum(1)
            masses.append(mass.cpu())
            group_q.append(q.mean(1).cpu())
            modules.extend(prompts.modules)
            h_means.append(torch.stack(recording.states, 1).float().view(PROMPTS, ROWS, EARLY, -1).mean(1).half().cpu())
            if c < args.read_chunks:
                wide.append((normalized(weighted_sum(y, a.clamp(min=0)).sum(1), mass).float(), normalized(weighted_sum(y, shuffled.clamp(min=0)).sum(1), mass_null).float(),
                             normalized(weighted_sum(y[:, 0], a[:, 0].clamp(min=0)), positive_scale(a[:, 0])).float(), normalized(weighted_sum(y[:, 0], shuffled[:, 0].clamp(min=0)), positive_scale(shuffled[:, 0])).float()))
            events.progress("chunk", c + 1, time.perf_counter() - started, args.chunks)
            if (c + 1) % 40 == 0:
                print("chunk", c + 1, round(time.perf_counter() - started), flush=True)
        collect_seconds = time.perf_counter() - started

        labels = torch.as_tensor(np.unique(np.array(modules), return_inverse=True)[1].reshape(args.chunks, PROMPTS), device=device)
        stored = {name: torch.stack(v).to(device) for name, v in totals.items()}
        mass_of = {"pos": torch.stack(masses).float().to(device), "signed": torch.stack(masses).float().to(device)}
        for k in range(FOLDS):
            mass_of[f"null{k}"] = mass_of[f"signed_null{k}"] = torch.stack(null_masses[k]).float().to(device)
        h_all = torch.stack(h_means).to(device)
        split = args.read_chunks
        fit_chunks = torch.arange(split, args.chunks, device=device)

        def fit_of(name, keep):
            return stored[name][keep].flatten(0, 1), mass_of[name][keep].flatten(0, 1), labels[keep].flatten(0, 1), h_all[keep].flatten(0, 1)

        # Split-half: how much of each table repeats on separate prompts, against the first null.
        halves = {}
        read_h, read_labels = h_all[:split].flatten(0, 1), labels[:split].flatten(0, 1)
        for name in ("pos", *(f"null{k}" for k in range(FOLDS))):
            one, two = (fit_of(name, fit_chunks[fit_chunks % 2 == side]) for side in (0, 1))
            halves[name] = {family: split_cosine(*tables) for family, tables in (
                ("slot", (slot_table(one[0], one[1]), slot_table(two[0], two[1]))),
                ("module", (module_table(one[0], one[1], one[2], read_labels), module_table(two[0], two[1], two[2], read_labels))),
                ("neighbour", (neighbour_table(read_h, one[3], one[0], one[1]), neighbour_table(read_h, two[3], two[0], two[1]))))}
        fit_h, fit_labels = h_all[split:].flatten(0, 1), labels[split:].flatten(0, 1)
        neighbours = {"same_module": same_module_share(read_h, fit_h, read_labels, fit_labels), "same_module_by_chance": float(fit_labels.bincount().double().div(len(fit_labels)).square().sum())}

        cells = ["plain", "n128", "n128_null", "n128_early", "n128_early_null", "n128_early_dose", "n128_early_dose_null", "n16", "n16_null", "n16_early", "n16_early_null",
                 *[f"n128_{i}_{j}" for i, j in RANGES]]
        table_cells = [*(f"{family}{suffix}" for family in FAMILIES for suffix in ("", "_null")), "signed_module", "signed_module_null", "signed_neighbour", "signed_neighbour_null"]
        reads = {name: [] for name in cells}
        table_reads = {name: [] for name in table_cells}
        shares = {"n128": [], "n16": []}

        def padded(table):
            return torch.cat([table, torch.zeros(PROMPTS, THINK - EARLY, table.shape[-1], dtype=table.dtype, device=device)], 1)

        for c in range(args.read_chunks):
            prompts = prompts_of(c)
            positive, null, one, one_null = wide[c]
            norms = {"n128": READ_NORM, "n128_null": READ_NORM, "n128_early": READ_NORM, "n128_early_null": READ_NORM, "n16": READ_NORM, "n16_null": READ_NORM, "n16_early": READ_NORM, "n16_early_null": READ_NORM,
                     "n128_early_dose": ALL_SLOT_DOSE * EARLY ** .5, "n128_early_dose_null": ALL_SLOT_DOSE * EARLY ** .5} | {f"n128_{i}_{j}": ALL_SLOT_DOSE * (j - i) ** .5 for i, j in RANGES}
            shifts = {"n128": positive, "n128_null": null, "n16": one, "n16_null": one_null, "n128_early": in_range(positive, 0, EARLY), "n128_early_null": in_range(null, 0, EARLY),
                      "n128_early_dose": in_range(positive, 0, EARLY), "n128_early_dose_null": in_range(null, 0, EARLY), "n16_early": in_range(one, 0, EARLY), "n16_early_null": in_range(one_null, 0, EARLY)} | {f"n128_{i}_{j}": in_range(positive, i, j) for i, j in RANGES}
            shares["n128"].append(early_energy_share(positive, EARLY).cpu())
            shares["n16"].append(early_energy_share(one, EARLY).cpu())
            for name in cells:
                noise_map = None if name == "plain" else thought_map(delta=to_norm(shifts[name].float(), norms.get(name, READ_NORM)), group=ROWS, lam=1.0)
                reads[name].append(run(prompts, SEED_DOMAIN + 2**24 + c * 64, noise_map=noise_map)[1].mean(1).cpu())
            events.progress("read", c + 1, time.perf_counter() - started, args.read_chunks)
            if (c + 1) % 8 == 0:
                print("read", c + 1, round(time.perf_counter() - started), flush=True)
                np.savez_compressed(args.out / "reads_partial.npz", **{name: torch.cat(v).numpy() for name, v in reads.items()})

        q_collected = torch.stack(group_q).double().numpy()
        panel = cross_fit_panel(q_collected, FOLDS, args.read_chunks * PROMPTS // FOLDS, skip=args.read_chunks)
        table_fold = []
        for b in range(args.read_chunks):
            fold, batch = b % FOLDS, b // FOLDS
            where = torch.as_tensor(panel[fold][batch * PROMPTS:(batch + 1) * PROMPTS], device=device)
            prompts = env.train.select([plan.indices[first + int(i)] for i in where])
            read_chunk, read_prompt = where // PROMPTS, where % PROMPTS
            read_h, read_labels = h_all[read_chunk, read_prompt], labels[read_chunk, read_prompt]
            keep = torch.arange(args.chunks, device=device)
            keep = keep[keep % FOLDS != fold]
            shifts = {}
            for name, suffix in (("pos", ""), (f"null{fold}", "_null")):
                total, mass, fit_labels, fit_h = fit_of(name, keep)
                shifts[f"slot{suffix}"] = padded(slot_table(total, mass).expand(PROMPTS, -1, -1))
                shifts[f"module{suffix}"] = padded(module_table(total, mass, fit_labels, read_labels))
                shifts[f"neighbour{suffix}"] = padded(neighbour_table(read_h, fit_h, total, mass))
            for name, suffix in (("signed", ""), (f"signed_null{fold}", "_null")):
                total, mass, fit_labels, fit_h = fit_of(name, keep)
                shifts[f"signed_module{suffix}"] = padded(module_table(total, mass, fit_labels, read_labels))
                shifts[f"signed_neighbour{suffix}"] = padded(neighbour_table(read_h, fit_h, total, mass))
            for name in table_cells:
                noise_map = thought_map(delta=to_norm(shifts[name].float(), READ_NORM), group=ROWS, lam=1.0)
                table_reads[name].append(run(prompts, SEED_DOMAIN + 2**25 + b * 64, noise_map=noise_map)[1].mean(1).cpu())
            table_fold.append(fold)
            events.progress("table_read", b + 1, time.perf_counter() - started, args.read_chunks)
    reads = {name: torch.cat(v).numpy() for name, v in reads.items()}
    table_reads = {name: torch.cat(v).numpy() for name, v in table_reads.items()}
    rng = np.random.default_rng(0)
    base = reads["plain"]
    q_prompt = torch.cat(group_q).double().numpy()
    mid = in_q_mid(q_prompt[:len(base)])
    pairs = ("n128", "n128_early", "n128_early_dose", "n16", "n16_early")

    def effect(k, mask=slice(None)):
        return reads[k][mask] - reads[f"{k}_null"][mask]

    def table_effect(k):
        return table_reads[k] - table_reads[f"{k}_null"]

    oracle = effect("n128_early", mid)
    fold_of = np.repeat(np.array(table_fold), PROMPTS)
    energy = {k: torch.cat(v).double().numpy() for k, v in shares.items()}
    adjusted = effect("n128_early_dose") * np.sqrt(energy["n128"] / (EARLY / THINK))
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "chunks": args.chunks, "read_prompts": len(base), "read_norm": READ_NORM, "all_slot_dose": ALL_SLOT_DOSE, "early": EARLY,
               "plain": float(base.mean()), "collect_seconds": collect_seconds, "q_mid_share": float(mid.mean()),
               "minus_null": {k: paired(reads[k], reads[f"{k}_null"], rng) for k in pairs}, "minus_null_q_mid": {k: paired(reads[k][mid], reads[f"{k}_null"][mid], rng) for k in pairs},
               "minus_plain": {k: paired(v, base, rng) for k, v in reads.items() if k != "plain"},
               "dose_ratio": ratio_interval(effect("n128_early_dose"), effect("n128"), rng), "early_energy_share": {k: float(v.mean()) for k, v in energy.items()}, "phi_equal_dose": ratio_interval(adjusted, effect("n128"), rng),
               "n16_early_over_all_at_norm": ratio_interval(effect("n16_early"), effect("n16"), rng),
               "profile_dose_q_mid": {f"{i}_{j}": paired(reads[f"n128_{i}_{j}"][mid], base[mid], rng) for i, j in RANGES},
               "table_prompts": len(fold_of), "tables_q_mid_corrected": {f: corrected(table_reads[f], table_reads[f"{f}_null"], rng, len(FAMILIES)) for f in FAMILIES},
               "share_of_early_oracle_q_mid": {f: independent_ratio(table_effect(f), oracle, rng, tests=len(FAMILIES)) for f in FAMILIES},
               "tables_q_mid_by_fold": {f: [float(table_effect(f)[fold_of == k].mean()) for k in range(FOLDS)] for f in FAMILIES},
               "split_half_cosines": halves, "split_half_reliability": {name: {f: spearman_brown(v) for f, v in cosines.items()} for name, cosines in halves.items()}, "neighbours": neighbours,
               "signed_q_mid": {f: paired(table_reads[f"signed_{f}"], table_reads[f"signed_{f}_null"], rng) for f in ("module", "neighbour")},
               "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", q=q_prompt, modules=np.array(modules), fold=fold_of, early_energy_n128=energy["n128"], early_energy_n16=energy["n16"], **{f"read_{k}": v for k, v in reads.items()}, **{f"table_{k}": v for k, v in table_reads.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
