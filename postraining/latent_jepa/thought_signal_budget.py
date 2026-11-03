"""FM3: how much reward direction do thought noise weights carry at N 16, and can any state-shared shift read it (CUDA; queue through mlq)?

Frozen K = 100 policy, no trained head. First order, a shift d of thought noise moves q by d . g, so the value of a
shift is its direction's overlap with g, and the fair comparison between shifts is at one norm. Primary reads, on
one seed per chunk across cells and held-out prompts: per-prompt shifts from 128, 32 and 16 rows, the positive
control and the answer at N 16; and tables from other prompts, per slot, per module and slot, and by neighbours in h,
with FM2's estimand, the mass-weighted mean, as the simple baseline a head or flow would have to beat. Each has a
permuted-weight null. Cross-group and cross-block energies are recorded as descriptions. Reading rule: NOTES.md 2026-11-02."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .diagnostic_events import DiagnosticEvents
from .marginal import expected_exact_match
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK, thought_map
from .tl1_probe import permuted

SCHEMA = "latent_thought_signal_budget/v2"
SEED_DOMAIN = 0x7F3 << 40
PROMPTS = 32
GROUPS = ROWS // GROUP
NEIGHBOURS = 64
PROBE_SLOTS = (10, 50, 90)
LAGS = (-5, -2, -1, 0, 1)
HEAVY_CHUNKS = 32
READ_NORM = 32.0
EARLY = 8
STRATA = {"q_low": (0.0, 0.01), "q_mid": (0.01, 0.99), "q_high": (0.99, 1.01)}


def weighted_sum(y: torch.Tensor, coefficient: torch.Tensor) -> torch.Tensor:
    """(..., R, K, k) noise and (..., R) coefficients: (..., K, k) sum c y, in double so tiny coefficients survive."""
    return (coefficient[..., None, None].double() * y.double()).sum(-3)


def positive_scale(a: torch.Tensor) -> torch.Tensor:
    """(..., R) coefficients: positive mass, which equals negative mass when they sum to zero."""
    return a.clamp(min=0).sum(-1)


def normalized(total: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """(..., K, k) and (...): total / mass, zero without mass."""
    return torch.where((mass > 0)[..., None, None], total / mass.clamp(min=1e-300)[..., None, None], torch.zeros_like(total))


def to_norm(shift: torch.Tensor, norm: float) -> torch.Tensor:
    """(P, K, k): each prompt's whole shift rescaled to ``norm``; a zero shift stays zero."""
    size = shift.square().sum((1, 2), keepdim=True).sqrt()
    return torch.where(size > 0, shift * norm / size.clamp(min=1e-300), torch.zeros_like(shift))


def cross_groups(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """(P, G, K, k) twice: (P, K) mean over ordered pairs of different groups of x_g . z_h, summed over k."""
    g = x.shape[1]
    x, z = x.double(), z.double()
    return ((x.sum(1) * z.sum(1)).sum(-1) - (x * z).sum(-1).sum(1)) / (g * (g - 1))


def block_energy(x: torch.Tensor) -> tuple[float, float]:
    """(B, ...) block means: the mean of m_a . m_b over different blocks, and its delete-one-block standard error."""
    b = x.shape[0]
    m = x.reshape(b, -1).double()
    total, squares = m.sum(0), m.square().sum(-1)
    whole = (total.square().sum() - squares.sum()) / (b * (b - 1))
    rest = total[None] - m
    delete = (rest.square().sum(-1) - (squares.sum() - squares)) / ((b - 1) * (b - 2))
    return float(whole), float(((b - 1) / b * (delete - delete.mean()).square().sum()).sqrt())


def module_energy(total: torch.Tensor, mass: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """(B, P, K, k) totals, (B, P) mass and labels: each module's cross-block energy of its mass-weighted mean, averaged by mass."""
    values, weights = [], []
    for label in labels.unique():
        chosen = labels == label
        block_mass = (mass * chosen).sum(1)
        kept = block_mass > 0
        if int(kept.sum()) < 3:
            continue
        means = (total * chosen[:, :, None, None]).sum(1)[kept] / block_mass[kept][:, None, None]
        values.append(block_energy(means))
        weights.append(float(block_mass.sum()))
    weight = np.array(weights) / sum(weights)
    return float(sum(w * v[0] for w, v in zip(weight, values))), float(sum((w * v[1]) ** 2 for w, v in zip(weight, values)) ** .5)


def slot_table(total: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """(P, K, k) totals, (P,) mass: (K, k) the mass-weighted mean."""
    return total.sum(0) / mass.sum().clamp(min=1e-300)


def module_table(total: torch.Tensor, mass: torch.Tensor, labels: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Fit (P, K, k), (P,), (P,) and wanted (Q,) labels: (Q, K, k) each module's mass-weighted mean, zero for a module never fit."""
    out = torch.zeros(len(wanted), *total.shape[1:], dtype=total.dtype, device=total.device)
    for label in wanted.unique():
        chosen = labels == label
        if chosen.any():
            out[wanted == label] = slot_table(total[chosen], mass[chosen])
    return out


def neighbour_table(h_read: torch.Tensor, h_fit: torch.Tensor, total: torch.Tensor, mass: torch.Tensor, k: int = NEIGHBOURS) -> torch.Tensor:
    """(Q, K, H), (P, K, H), (P, K, d), (P,): (Q, K, d) per slot, the mass-weighted mean over the k fit prompts nearest by
    the state's cosine. A slot's noise follows its state, so a neighbour's noise there does not choose it."""
    out = torch.zeros(h_read.shape[0], *total.shape[1:], dtype=total.dtype, device=total.device)
    for s in range(total.shape[1]):
        centre = h_fit[:, s].float().mean(0)
        fit = torch.nn.functional.normalize(h_fit[:, s].float() - centre, dim=-1)
        read = torch.nn.functional.normalize(h_read[:, s].float() - centre, dim=-1)
        picks = (read @ fit.T).topk(k, dim=-1).indices
        out[:, s] = total[picks, s].sum(1) / mass[picks].sum(1, keepdim=True).clamp(min=1e-300)
    return out


def second_moment_cross(y: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """(P, G, R, K, k) noise, (P, G, R) weights normalized in the group: (P, K) cross-group estimate of
    ||S - I||_F^2, S = E_w[y y^T], which is E[(y_a . y_b)^2] - 2 E_w||y||^2 + k for a and b from independent groups."""
    p, g, r, slots, k = y.shape
    rows = y.reshape(p, g * r, slots, k).transpose(1, 2).reshape(p * slots, g * r, k).float()
    weight = n.reshape(p, g * r).double()
    pair = (weight[:, :, None] * weight[:, None, :]).repeat_interleave(slots, 0)
    # Rows of one group never pair: their noise is shared with their own weights.
    same = torch.arange(g, device=y.device).repeat_interleave(r)
    pair = pair.masked_fill(same[:, None] == same[None, :], 0.0)
    squared = (rows @ rows.transpose(1, 2)).double().square()
    totals = pair.sum((1, 2))
    row_weight = weight.repeat_interleave(slots, 0)
    trace = (row_weight * rows.double().square().sum(-1)).sum(-1) / row_weight.sum(-1).clamp(min=1e-300)
    return (((squared * pair).sum((1, 2)) / totals.clamp(min=1e-300) - 2 * trace + k) * (totals > 0)).view(p, slots)


def kish_share(w: torch.Tensor) -> float:
    """Effective rows over rows: (sum w)^2 / (n sum w^2)."""
    w = w.double().reshape(-1)
    return float(w.sum().square() / (w.numel() * w.square().sum()))


def main(argv=None):
    from .maxrl import maxrl_coefficients
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=27700)
    ap.add_argument("--chunks", type=int, default=120)
    ap.add_argument("--read-chunks", type=int, default=32)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM3 requires CUDA; no CPU fallback")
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
    first = args.start * 64
    if args.start < contract["prefix"]["size"] // 64 + iteration or first + args.chunks * PROMPTS > len(plan.indices):
        raise SystemExit("--start reaches seen batches, or the plan is too short")

    class Recording:
        """The ``std`` that keeps each thought's own state. Static-KV states are views of a graph buffer: copied."""

        def __init__(self):
            self.states = []

        def __call__(self, h):
            if len(self.states) < THINK:
                self.states.append(h.clone())
            return std(h)

    def prompts_of(c):
        return env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])

    def run(prompts, seed, recording=None, noise_map=None):
        lattice = env.answer_lattice(prompts, ROWS, device)
        ro = env.rollout(actor, decoder, prompts, std=recording or std, group=ROWS, horizon=lattice.horizon,
                         generator=torch.Generator(device=device).manual_seed(seed), noise_map=noise_map)
        return ro, expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(PROMPTS, ROWS)

    within = {f"within_{name}": [] for name in ("pos", "null", "signed", "signed_null")} | {f"slope_{name}": [] for name in ("pos", "null", "signed", "signed_null")} | {"noise_pos": [], "noise_signed": []}
    totals = {name: [] for name in ("pos", "null")}
    masses, null_masses, group_q, modules, h_means, per_row_w = [], [], [], [], [], []
    second, second_null, within_share, probes_h, probes_y, interaction, interaction_null = [], [], [], [], [], [], []
    pcs, parity = None, None
    shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
    read_shifts = []
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = prompts_of(c)
            recording = Recording()
            ro, q = run(prompts, SEED_DOMAIN + c * 64, recording)
            h_rows = torch.stack(recording.states, 1).float()
            if c == 0:
                parity = float((h_rows - latent_policy(actor, std, ro, states=True)[2][:, :THINK].float()).abs().max())
                if parity > 1e-2:
                    raise SystemExit(f"recorded states are not the replayed states: {parity}")
            y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()
            q_groups = q.view(PROMPTS, GROUPS, GROUP)
            a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
            shuffled = permuted(a.reshape(-1, GROUP), shuffle).view_as(a)
            mass, mass_null = positive_scale(a), positive_scale(shuffled)
            pos, null = weighted_sum(y, a.clamp(min=0)), weighted_sum(y, shuffled.clamp(min=0))
            signed, signed_null = weighted_sum(y, a), weighted_sum(y, shuffled)
            # E[(q - q_bar) y] = (1 - 1 / N) g: N - 1 makes the group's estimate of g unbiased.
            stein = weighted_sum(y, q_groups - q_groups.mean(-1, keepdim=True)) / (GROUP - 1)
            shifts = {"pos": normalized(pos, mass), "null": normalized(null, mass_null), "signed": normalized(signed, mass), "signed_null": normalized(signed_null, mass_null)}
            for name, x in shifts.items():
                within[f"within_{name}"].append(cross_groups(x, x).cpu())
                within[f"slope_{name}"].append(cross_groups(x, stein).cpu())
            within["noise_pos"].append(shifts["pos"].square().sum(-1).mean(1).cpu())
            within["noise_signed"].append(shifts["signed"].square().sum(-1).mean(1).cpu())
            totals["pos"].append(pos.sum(1).float().cpu())
            totals["null"].append(null.sum(1).float().cpu())
            masses.append(mass.sum(1).cpu())
            null_masses.append(mass_null.sum(1).cpu())
            group_q.append(q.mean(1).cpu())
            modules.extend(prompts.modules)
            h = h_rows.view(PROMPTS, ROWS, THINK, -1)
            h_means.append(h.mean(1).half().cpu())
            per_row_w.append(a.clamp(min=0).reshape(-1).cpu())
            if c < HEAVY_CHUNKS:
                for store, weights in ((second, a), (second_null, shuffled)):
                    n = weights.clamp(min=0) / positive_scale(weights)[:, :, None].clamp(min=1e-300)
                    store.append(second_moment_cross(y, n).cpu())
                # How earlier noise enters h: the row's part of each state, and what a linear read of it recovers.
                centred = h - h.mean(1, keepdim=True)
                within_share.append((centred.square().sum(-1).mean((0, 1)) / (h - h.mean((0, 1), keepdim=True)).square().sum(-1).mean((0, 1))).cpu())
                raw = ro.think_noise.view(PROMPTS * ROWS, THINK, -1).float()
                rows_h = centred[:, :, list(PROBE_SLOTS)].reshape(PROMPTS * ROWS, len(PROBE_SLOTS), -1)
                probes_h.append(rows_h.half().cpu())
                probes_y.append(torch.stack([raw[:, [s + lag for s in PROBE_SLOTS]] for lag in LAGS], 1).half().cpu())
                if pcs is None:
                    flat = rows_h.reshape(-1, rows_h.shape[-1])
                    pcs = torch.linalg.eigh(flat.T.double() @ flat.double()).eigenvectors[:, -8:].float()
                else:
                    x_row = rows_h @ pcs
                    x_row = x_row / x_row.std((0, 1), keepdim=True).clamp(min=1e-6)
                    target = raw[:, list(PROBE_SLOTS)]
                    for store, weights in ((interaction, a), (interaction_null, shuffled)):
                        w = weights.reshape(-1, 1, 1, 1).float()
                        store.append(((w * x_row[:, :, :, None] * target[:, :, None, :]).sum(0) / positive_scale(weights).sum().clamp(min=1e-30).float()).double())
            if c < args.read_chunks:
                def rows_shift(coefficient, groups):
                    return normalized(weighted_sum(y[:, :groups], coefficient[:, :groups]).sum(1), positive_scale(coefficient[:, :groups].clamp(min=0)).sum(1))

                def early(shift):
                    return torch.cat([shift[:, :EARLY], torch.zeros_like(shift[:, EARLY:])], 1)

                pos16, null16 = rows_shift(a.clamp(min=0), 1), rows_shift(shuffled.clamp(min=0), 1)
                read_shifts.append({"n128": rows_shift(a.clamp(min=0), GROUPS), "n128_null": rows_shift(shuffled.clamp(min=0), GROUPS), "n32": rows_shift(a.clamp(min=0), 2),
                                    "n16": pos16, "n16_null": null16, "n16_early": early(pos16), "n16_early_null": early(null16),
                                    "signed16": normalized(weighted_sum(y[:, 0], a[:, 0]), mass[:, 0]), "signed16_null": normalized(weighted_sum(y[:, 0], shuffled[:, 0]), mass_null[:, 0])})
            if (c + 1) % 20 == 0:
                events.progress("chunk", c + 1, time.perf_counter() - started, args.chunks)
                print("chunk", c + 1, round(time.perf_counter() - started), flush=True)
        collect_seconds = time.perf_counter() - started

        labels_all = torch.as_tensor(np.unique(np.array(modules), return_inverse=True)[1].reshape(args.chunks, PROMPTS), device=device)
        stored = {name: torch.stack(v).to(device) for name, v in totals.items()}  # (B, P, K, k)
        mass_all = {"pos": torch.stack(masses).float().to(device), "null": torch.stack(null_masses).float().to(device)}
        h_all = torch.stack(h_means).to(device)
        split = args.read_chunks
        tables = {}
        for name in ("pos", "null"):
            total, mass = stored[name][split:].flatten(0, 1), mass_all[name][split:].flatten(0, 1)
            fit_labels, fit_h = labels_all[split:].flatten(0, 1), h_all[split:].flatten(0, 1)
            suffix = "" if name == "pos" else "_null"
            tables[f"slot{suffix}"] = slot_table(total, mass)
            tables[f"module_labels{suffix}"] = (total, mass, fit_labels)
            tables[f"neighbour_args{suffix}"] = (fit_h, total, mass)

        cells = ("plain", "n128", "n128_null", "n32", "n16", "n16_null", "signed16", "signed16_null", "n16_early", "n16_early_null",
                 "slot", "slot_null", "module", "module_null", "neighbour", "neighbour_null")
        reads = {name: [] for name in cells}
        table_overlap = {name: [] for name in ("slot", "slot_null", "module", "module_null", "neighbour", "neighbour_null")}
        for c in range(args.read_chunks):
            prompts = prompts_of(c)
            shifts = dict(read_shifts[c])
            wanted = labels_all[c]
            for suffix in ("", "_null"):
                shifts[f"slot{suffix}"] = tables[f"slot{suffix}"].expand(PROMPTS, -1, -1)
                shifts[f"module{suffix}"] = module_table(*tables[f"module_labels{suffix}"], wanted)
                fit_h, total, mass = tables[f"neighbour_args{suffix}"]
                shifts[f"neighbour{suffix}"] = neighbour_table(h_all[c], fit_h, total, mass)
            # What the read prompts' own rewards say of a table: its overlap with their shift, independent of its noise.
            own = stored["pos"][c].double() / mass_all["pos"][c].double().sum().clamp(min=1e-300)
            for name in table_overlap:
                table_overlap[name].append(float((shifts[name].double() * own).sum()))
            # One seed across the cells of a chunk: the same base noise, new against the collection's.
            for name in cells:
                noise_map = None if name == "plain" else thought_map(delta=to_norm(shifts[name].float(), READ_NORM), group=ROWS, lam=1.0)
                reads[name].append(run(prompts, SEED_DOMAIN + 2**24 + c * 64, noise_map=noise_map)[1].mean(1).cpu())
            if (c + 1) % 8 == 0:
                events.progress("read", c + 1, time.perf_counter() - started, args.read_chunks)
                print("read", c + 1, round(time.perf_counter() - started), flush=True)
        reads = {name: torch.cat(v).numpy() for name, v in reads.items()}
        read_seconds = time.perf_counter() - started - collect_seconds
        rng = np.random.default_rng(0)

        q_prompt = torch.cat(group_q).double()
        within_all = {k: torch.cat(v).double() for k, v in within.items()}

        def summarize(x: torch.Tensor) -> list[float]:
            value = x.numpy()
            return [float(value.mean()), float(value.std() / len(value) ** .5)]

        summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "prompts": len(q_prompt), "rows_per_prompt": ROWS, "group": GROUP, "read_norm": READ_NORM,
                   "state_parity_max_abs": parity, "q": float(q_prompt.mean()), "strata_share": {k: float(((q_prompt >= lo) & (q_prompt < hi)).double().mean()) for k, (lo, hi) in STRATA.items()},
                   "collect_seconds": collect_seconds, "read_seconds": read_seconds}
        base = reads["plain"]
        read_q = q_prompt[:len(base)]
        pairs = {"n128": "n128_null", "n16": "n16_null", "signed16": "signed16_null", "n16_early": "n16_early_null", "slot": "slot_null", "module": "module_null", "neighbour": "neighbour_null"}
        summary["reads"] = {"plain": float(base.mean()), "minus_plain": {k: paired(v, base, rng) for k, v in reads.items() if k != "plain"}, "minus_null": {k: paired(reads[k], reads[n], rng) for k, n in pairs.items()},
                            "n128_minus_n32": paired(reads["n128"], reads["n32"], rng), "n32_minus_n16": paired(reads["n32"], reads["n16"], rng), "signed16_minus_n16": paired(reads["signed16"], reads["n16"], rng),
                            "minus_null_by_stratum": {stratum: {k: paired(reads[k][mask], reads[n][mask], rng) for k, n in pairs.items()} for stratum, (lo, hi) in STRATA.items() for mask in [((read_q >= lo) & (read_q < hi)).numpy()]},
                            "table_overlap_with_read_shifts": {k: [float(np.mean(v)), float(np.std(v) / len(v) ** .5)] for k, v in table_overlap.items()}}
        # Descriptions: total over 6400 dimensions. Within-prompt energies are not powered at this data rate.
        summary["within_prompt"] = {k: summarize(v.sum(-1)) for k, v in within_all.items()}
        summary["within_prompt_by_stratum"] = {k: {name: summarize(v.sum(-1)[(q_prompt >= lo) & (q_prompt < hi)]) for name, v in within_all.items()} for k, (lo, hi) in STRATA.items()}
        summary["within_prompt_by_slot_decile"] = {name: [float(v[:, i:i + 10].sum(-1).mean()) for i in range(0, THINK, 10)] for name, v in within_all.items() if name.startswith(("within", "slope"))}
        summary["covariance_tilt_energy"] = {"pos": summarize(torch.cat(second).sum(-1)), "null": summarize(torch.cat(second_null).sum(-1))}
        summary["across_prompts"] = {}
        for name in ("pos", "null"):
            block_mass = mass_all[name].sum(1).double()
            blocks = stored[name].sum(1).double() / block_mass[:, None, None]
            summary["across_prompts"][name] = {"constant_all_slots": [v * THINK for v in block_energy(blocks.mean(1))], "per_slot": list(block_energy(blocks)), "module_slot": list(module_energy(stored[name].double(), mass_all[name].double(), labels_all))}
        summary["h_within_prompt_share"] = {str(s): float(torch.stack(within_share).mean(0)[s]) for s in (0, 1, 2, 5, 10, 25, 50, 75, 99)}
        h_probe, y_probe = torch.cat(probes_h).to(device).double(), torch.cat(probes_y).to(device).double()
        cut = len(h_probe) * 3 // 4
        decoded = {}
        for i, slot in enumerate(PROBE_SLOTS):
            x_fit, x_test = h_probe[:cut, i], h_probe[cut:, i]
            solver = torch.linalg.cholesky(x_fit.T @ x_fit + 1e-3 * len(x_fit) * torch.eye(x_fit.shape[-1], dtype=x_fit.dtype, device=device))
            for j, lag in enumerate(LAGS):
                beta = torch.cholesky_solve(x_fit.T @ y_probe[:cut, j, i], solver)
                error = (y_probe[cut:, j, i] - x_test @ beta).square().mean()
                decoded[f"slot{slot}_lag{lag}"] = float(1 - error / y_probe[cut:, j, i].square().mean())
        summary["held_out_r2_noise_from_within_prompt_h"] = decoded
        summary["row_interaction_energy"] = {"pos": list(block_energy(torch.stack(interaction))), "null": list(block_energy(torch.stack(interaction_null)))}
        weights = torch.cat(per_row_w)
        mass = torch.cat(masses).double()
        ordered = mass.sort(descending=True).values
        summary["weight_budget"] = {"kish_row_share": kish_share(weights), "positive_row_share": float((weights > 0).double().mean()), "prompt_kish_share": kish_share(mass),
                                    "prompt_mass_top_10pct": float(ordered[:len(ordered) // 10].sum() / ordered.sum()), "prompt_mass_top_25pct": float(ordered[:len(ordered) // 4].sum() / ordered.sum()),
                                    "prompt_mass_share_by_stratum": {k: float(mass[(q_prompt >= lo) & (q_prompt < hi)].sum() / mass.sum()) for k, (lo, hi) in STRATA.items()}}
    summary["seconds"] = time.perf_counter() - started
    summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    np.savez_compressed(args.out / "per_prompt.npz", q=q_prompt.numpy(), modules=np.array(modules), mass=mass.numpy(), **{f"read_{k}": v for k, v in reads.items()}, **{k: v.sum(-1).numpy() for k, v in within_all.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
