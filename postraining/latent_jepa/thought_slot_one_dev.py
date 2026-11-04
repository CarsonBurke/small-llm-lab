"""FM8: does FM7's deployable slot 1 readout, a nearest-prompt lookup by the row's own state in a bank built from train
rollouts, carry reward direction to sealed prompts, what does it gain over plain sampling, and how local should it be
(CUDA; queue through mlq)?

Frozen K = 100 policy. The bank holds about 7700 train prompts' slot 1 signed totals, positive mass and prompt-mean
states. Sealed prompts are a fixed permutation of the sealed pool; a selection rollout sets q_mid and the sealed oracle,
and reads use a separate seed. Readout cells have a null from a bank of within-group-permuted weights, which picks the
same neighbours. Dev is a hash split of train's source, so its unselected panel is a deployment read, not a transfer
test. Reading rule: NOTES.md 2026-11-02."""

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
from .thought_early_transfer import in_q_mid, ratio_interval
from .thought_signal_budget import NEIGHBOURS, PROMPTS, normalized, positive_scale, weighted_sum
from .thought_slot_one_readout import SLOT, per_row, slot_map
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK
from .tl1_probe import permuted

SCHEMA = "latent_thought_slot_one_dev/v1"
SEED_DOMAIN = 0x7F8 << 40
GROUPS = ROWS // GROUP
READ_NORM = 8.0
LOCALITY = (8, NEIGHBOURS, 256)
PANEL_CELLS = ("plain", "row4", "row8", "row8_null")


def nearest(h: torch.Tensor, bank: torch.Tensor, k: int) -> torch.Tensor:
    """(R, k) indices of the k bank states nearest each row by cosine about the bank's centre, as FM7's readout picks them."""
    centre = bank.float().mean(0)
    fit = torch.nn.functional.normalize(bank.float() - centre, dim=-1)
    return (torch.nn.functional.normalize(h.float() - centre, dim=-1) @ fit.T).topk(k, dim=-1).indices


def nearest_mean(picks: torch.Tensor, total: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """(R, d): the mass-weighted mean signed total over each row's picks; zero where they carry no mass."""
    return total[picks].sum(1) / mass[picks].sum(1, keepdim=True).clamp(min=torch.finfo(mass.dtype).tiny)


def q_mid_rows(q: np.ndarray, wanted: int) -> np.ndarray:
    """Positions, in selection order, of the first ``wanted`` q_mid prompts; fewer if the selection holds fewer."""
    return np.flatnonzero(in_q_mid(q))[:wanted]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--start", type=int, default=28240)
    ap.add_argument("--chunks", type=int, default=240)
    ap.add_argument("--max-select-chunks", type=int, default=192)
    ap.add_argument("--read-chunks", type=int, default=32)
    ap.add_argument("--panel-chunks", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM8 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM8 slot 1 readout on sealed and dev prompts, frozen a100; no training curve. NOTES.md 2026-11-02.")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    sealed = env._pool(corpus.splits["sealed"]).fitting_as_bytes(corpus.seq_len, corpus.slots + env.think_positions)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    first = args.start * 64
    if args.start < contract["prefix"]["size"] // 64 + iteration or first + args.chunks * PROMPTS > len(plan.indices):
        raise SystemExit("--start reaches seen batches, or the plan is too short")
    sealed_order = np.random.default_rng(0).permutation(len(sealed))
    dev_order = np.random.default_rng(0).permutation(len(env.dev))
    if len(sealed_order) < (args.max_select_chunks + args.panel_chunks) * PROMPTS or len(dev_order) < args.panel_chunks * PROMPTS:  # selection from the head, panels from the tail
        raise SystemExit(f"pools hold {len(sealed_order)} sealed and {len(dev_order)} dev prompts")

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
        """The ``std`` that hands a readout each state it is called on, before the draw it scales."""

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

    def collected(prompts, seed, shuffle):
        recording = Recording()
        ro, q = run(prompts, seed, recording)
        y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()[:, :, :, SLOT:SLOT + 1]
        a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
        return recording.state, q, y, a, permuted(a.reshape(-1, GROUP), shuffle).view_as(a)

    totals, null_totals, masses, h_means, train_modules = [], [], [], [], []
    shuffle = torch.Generator(device=device).manual_seed(SEED_DOMAIN - 1)
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            state, q, y, a, draw = collected(prompts, SEED_DOMAIN + c * 64, shuffle)
            totals.append(weighted_sum(y, a).sum(1)[:, 0].float())
            null_totals.append(weighted_sum(y, draw).sum(1)[:, 0].float())
            masses.append(positive_scale(a).sum(1).float())  # a permutation within groups keeps it
            h_means.append(state.float().view(PROMPTS, ROWS, -1).mean(1))
            train_modules.extend(prompts.modules)
            events.progress("bank", c + 1, time.perf_counter() - started, args.chunks)
        bank_h, bank_mass = torch.cat(h_means), torch.cat(masses)
        bank_total = {"": torch.cat(totals), "_null": torch.cat(null_totals)}
        train_labels = np.array(train_modules)
        bank_seconds = time.perf_counter() - started

        sealed_q, oracle, oracle_null, sealed_modules = [], [], [], []
        wanted = args.read_chunks * PROMPTS
        for c in range(args.max_select_chunks):  # until enough q_mid prompts: their share on sealed is not known in advance
            prompts = sealed.select(sealed_order[c * PROMPTS:(c + 1) * PROMPTS])
            _, q, y, a, draw = collected(prompts, SEED_DOMAIN + 2**23 + c * 64, shuffle)
            mass = positive_scale(a).sum(1)
            oracle.append(normalized(weighted_sum(y, a.clamp(min=0)).sum(1), mass)[:, 0].float())
            oracle_null.append(normalized(weighted_sum(y, draw.clamp(min=0)).sum(1), mass)[:, 0].float())
            sealed_q.append(q.mean(1).cpu())
            sealed_modules.extend(prompts.modules)
            events.progress("sealed_selection", c + 1, time.perf_counter() - started, args.max_select_chunks)
            if len(q_mid_rows(torch.cat(sealed_q).double().numpy(), wanted)) == wanted:
                break
        sealed_q = torch.cat(sealed_q).double().numpy()
        oracle, oracle_null = torch.cat(oracle), torch.cat(oracle_null)
        chosen = q_mid_rows(sealed_q, wanted)
        read_chunks = len(chosen) // PROMPTS  # short of wanted only if sealed's q_mid share is under 1 in 6
        if read_chunks < args.read_chunks // 2:
            raise SystemExit(f"{len(chosen)} q_mid sealed prompts, wanted {wanted}")
        chosen = chosen[:read_chunks * PROMPTS]

        own_module = []

        def readout(k, dose, suffix, labels=None):
            def shift(h):
                picks = nearest(h, bank_h, k)
                if labels is not None:
                    own_module.append(torch.as_tensor(train_labels[picks.cpu().numpy()] == labels[:, None]).float().mean(1).view(PROMPTS, ROWS).mean(1))
                return per_row(nearest_mean(picks, bank_total[suffix], bank_mass), dose)
            return shift

        def cell_map(name, labels=None):
            """A readout cell's ``noise_map`` and the ``std`` that feeds it, from names like row8, row8_null, k256, k256_null."""
            suffix = "_null" if name.endswith("_null") else ""
            base = name.removesuffix("_null")
            k, dose = (NEIGHBOURS, float(base[3:])) if base.startswith("row") else (int(base[1:]), READ_NORM)
            seen = Watching()
            return seen, slot_map(readout(k, dose, suffix, labels if name == "row8" else None), seen.states)

        cells = ["plain", "oracle", "oracle_null", "row8", "row8_null", "row4", "row4_null",
                 *(f"k{k}{s}" for k in LOCALITY if k != NEIGHBOURS for s in ("", "_null"))]
        reads = {name: [] for name in cells}
        for b in range(read_chunks):
            where = chosen[b * PROMPTS:(b + 1) * PROMPTS]
            prompts = sealed.select(sealed_order[where])
            labels = np.array(prompts.modules).repeat(ROWS)
            rows = torch.as_tensor(where, device=device)
            seed = SEED_DOMAIN + 2**25 + b * 64
            for name in cells:
                if name == "plain":
                    reads[name].append(run(prompts, seed)[1].mean(1).cpu())
                elif name.startswith("oracle"):
                    shift = per_row((oracle if name == "oracle" else oracle_null)[rows].repeat_interleave(ROWS, 0), READ_NORM)
                    reads[name].append(run(prompts, seed, noise_map=slot_map(lambda _, s=shift: s, [None]))[1].mean(1).cpu())
                else:
                    seen, noise_map = cell_map(name, labels)
                    reads[name].append(run(prompts, seed, recording=seen, noise_map=noise_map)[1].mean(1).cpu())
            events.progress("sealed_read", b + 1, time.perf_counter() - started, read_chunks)

        panels = {}
        for split, pool, order in (("sealed", sealed, sealed_order), ("dev", env.dev, dev_order)):
            panel = {name: [] for name in PANEL_CELLS}
            for b in range(args.panel_chunks):  # unselected prompts: every q stratum, as deployment would see them
                prompts = pool.select(order[len(order) - (b + 1) * PROMPTS:len(order) - b * PROMPTS])
                seed = SEED_DOMAIN + 2**24 + (b + (args.panel_chunks if split == "dev" else 0)) * 64
                for name in PANEL_CELLS:
                    if name == "plain":
                        panel[name].append(run(prompts, seed)[1].mean(1).cpu())
                    else:
                        seen, noise_map = cell_map(name)
                        panel[name].append(run(prompts, seed, recording=seen, noise_map=noise_map)[1].mean(1).cpu())
                events.progress(f"{split}_panel", b + 1, time.perf_counter() - started, args.panel_chunks)
            panels[split] = {name: torch.cat(v).numpy() for name, v in panel.items()}
    reads = {name: torch.cat(v).numpy() for name, v in reads.items()}
    own_module = torch.cat(own_module).numpy()
    rng = np.random.default_rng(0)

    def effect(k):
        return reads[k] - reads[f"{k}_null"]

    read_modules = np.array(sealed_modules)[chosen]
    keep = read_modules != "numbers__place_value"
    by_module = {str(m): {"prompts": int((read_modules == m).sum()), **{k: float(effect(k)[read_modules == m].mean()) for k in ("oracle", "row8", "k8", "k256")},
                          "own_module_share": float(own_module[read_modules == m].mean())} for m in sorted(set(read_modules))}
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "bank_prompts": int(len(bank_mass)), "sealed_pool": int(len(sealed_order)),
               "sealed_selected": int(len(sealed_q)), "sealed_q_mid_share": float(in_q_mid(sealed_q).mean()), "read_prompts": int(len(chosen)), "slot": SLOT,
               "plain_q_mid": float(reads["plain"].mean()), "bank_seconds": bank_seconds,
               "oracle_minus_null": paired(reads["oracle"], reads["oracle_null"], rng),
               "row8_minus_null": paired(reads["row8"], reads["row8_null"], rng),
               "row8_share_of_oracle": ratio_interval(effect("row8"), effect("oracle"), rng),
               "row4_minus_null": paired(reads["row4"], reads["row4_null"], rng),
               "locality_minus_null": {f"{k}": paired(reads[f"k{k}"], reads[f"k{k}_null"], rng) for k in LOCALITY if k != NEIGHBOURS},
               "locality_minus_row8": {f"{k}": paired(reads[f"k{k}"], reads["row8"], rng) for k in LOCALITY if k != NEIGHBOURS},
               "q_mid_minus_plain": {k: paired(v, reads["plain"], rng) for k, v in reads.items() if k != "plain"},
               "row8_minus_null_without_place_value": paired(reads["row8"][keep], reads["row8_null"][keep], rng),
               "own_module_share": float(own_module.mean()),
               "panels": {split: {"plain": float(p["plain"].mean()), **{f"{k}_minus_plain": paired(p[k], p["plain"], rng) for k in PANEL_CELLS if k != "plain"},
                                  "row8_minus_null": paired(p["row8"], p["row8_null"], rng)} for split, p in panels.items()},
               "by_module": by_module, "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", sealed_q=sealed_q, chosen=chosen, sealed_order=sealed_order, sealed_modules=np.array(sealed_modules),
                        train_modules=train_labels, own_module=own_module, **{f"read_{k}": v for k, v in reads.items()},
                        **{f"panel_{s}_{k}": v for s, p in panels.items() for k, v in p.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
