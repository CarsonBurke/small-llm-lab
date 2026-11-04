"""FM10: does FM9's slot 1 gain survive outside place_value on fresh prompts, and does it hold when distilled into the
actor's own mean head, with no added compute at inference (CUDA; queue through mlq)?

Frozen K = 100 policy and FM9's frozen students. Row states from fresh train rollouts fit a copy of ``mu_proj`` alone: on
slot 1's states its mean moves by what the student would add, sigma(h) times 8 along the student's direction, and on every
other thought and answer state it stays put. The states are detached, so there is no backbone gradient and no BPTT. The
null is the same fit to the null student. Reads are sealed prompts neither FM8 nor FM9 read, on a fresh selection: q_mid
at 128 rows, a fresh unselected panel, and a deterministic panel. No flow is trained. Reading rule: the FM10 entry in
docs/flow-matching-notes-20261102.md."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .diagnostic_events import DiagnosticEvents
from .env import TextEnv, load_pretrained
from .marginal import expected_exact_match
from .sft_onepass import make_plan
from .think_attribution_probe import paired
from .think_necessity import policy_at
from .thought_early_transfer import ratio_interval
from .thought_signal_budget import PROMPTS
from .thought_slot_one_dev import q_mid_rows
from .thought_slot_one_readout import SLOT, per_row, slot_map
from .thought_slot_one_student import Student
from .tl0_probe import POSITIONS, ROWS, THINK

SCHEMA = "latent_thought_slot_one_distill/v1"
SEED_DOMAIN = 0x7FA << 40
READ_NORM = 8.0
ANCHOR_ROWS = 8  # per prompt and state call, of the other thought and answer states
KEPT = torch.arange(0, ROWS * PROMPTS, ROWS // ANCHOR_ROWS)  # the same rows of every chunk
NEAR = 13  # the slots that share slot 1's compressed position: slot * POSITIONS // THINK == 0
GATE_DOSE, GATE_OFF = 4.0, 3.2  # half the student's norm; FM3's per-slot dose at all-slot norm 32
HELD_CHUNKS = 16
STEPS = 12000
BATCH = 8192
LR = 3e-4
PLACE_VALUE = "numbers__place_value"
FOUR = (PLACE_VALUE, "numbers__lcm", "numbers__gcd", "arithmetic__div")  # where FM8 and FM9's effect sat; a stratum fixed before this read
DET_BATCH = 1024
READ_CELLS = ("plain", "student", "student_null", "mean", "mean_null")
PANEL_CELLS = ("plain", "mean", "mean_null")


def fresh_blocks(pool: int, spent_head: int, spent_tail: int, sizes: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Consecutive, disjoint (start, stop) positions in a pool's fixed order, past its first ``spent_head`` and short of its
    last ``spent_tail``, which earlier reads used."""
    blocks, at = {}, spent_head
    for name, size in sizes.items():
        blocks[name] = at, at + size
        at += size
    if at > pool - spent_tail:
        raise SystemExit(f"{at} positions wanted of a pool with {pool - spent_tail} usable")
    return blocks


def strata(modules: np.ndarray) -> dict[str, np.ndarray]:
    """The registered prompt subsets of a read."""
    pv = modules == PLACE_VALUE
    return {"all": np.ones(len(modules), dtype=bool), "place_value": pv, "ex_place_value": ~pv, "ex_four": ~np.isin(modules, FOUR)}


def noise_units(head, frozen, std, h: torch.Tensor) -> torch.Tensor:
    """How far ``head``'s mean sits from ``frozen``'s at states ``h``, in units of the policy's std there."""
    with torch.no_grad():
        base, scale = frozen(h, None, False).float(), std(h)
    return (head(h, None, False).float() - base) / scale


def distill_mean(head, std, slot_h: torch.Tensor, slot_shift: torch.Tensor, anchors: dict[str, torch.Tensor], generator: torch.Generator,
                 steps: int = STEPS, batch: int = BATCH, lr: float = LR, log=None) -> dict[str, torch.Tensor]:
    """Fit ``head``'s parameters in place, in eval mode so its running statistics stay, so that its mean minus its starting
    mean is ``slot_shift`` noise units at ``slot_h`` and zero at each set in ``anchors``, every set weighted equally, however
    many rows it holds. The last parameters, after a cosine decay of the learning rate. The states come in detached, so
    nothing but ``head`` sees a gradient."""
    frozen = copy.deepcopy(head).eval().requires_grad_(False)
    head.eval().requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        s = torch.randint(len(slot_h), (batch,), generator=generator, device=slot_h.device)
        on = (noise_units(head, frozen, std, slot_h[s].float()) - slot_shift[s]).square().sum(-1).mean()
        off = sum(noise_units(head, frozen, std, h[torch.randint(len(h), (batch,), generator=generator, device=h.device)].float()).square().sum(-1).mean() for h in anchors.values())
        opt.zero_grad(set_to_none=True)
        (on + off).backward()
        opt.step()
        decay.step()
        if log is not None and step % 200 == 0:
            log(step, on.item(), off.item())
    head.requires_grad_(False)
    return {k: v.clone() for k, v in head.state_dict().items()}


def distill_report(head, frozen, std, slot_h: torch.Tensor, slot_shift: torch.Tensor, anchors: dict[str, torch.Tensor], block: int = 65536) -> dict[str, float]:
    """On held-out states: ``dose``, the mean move along the student's direction, in noise units (the student's own is its
    norm); ``cosine`` with it; ``size``, the RMS move at slot 1; and ``off_<name>``, the RMS move at each anchor set."""
    with torch.no_grad():
        moved = torch.cat([noise_units(head, frozen, std, h.float()) for h in slot_h.split(block)])
        unit = F.normalize(slot_shift, dim=-1)
        out = {"dose": float((moved * unit).sum(-1).mean()), "cosine": float(F.cosine_similarity(moved, unit, dim=-1).mean()),
               "size": float(moved.square().sum(-1).mean().sqrt())}
        for name, h in anchors.items():
            energy = torch.cat([noise_units(head, frozen, std, b.float()).square().sum(-1) for b in h.split(block)])
            out[f"off_{name}"] = float(energy.mean().sqrt())
    return out


def load_students(path: Path, digest: str, device) -> tuple[dict[str, Student], str]:
    """FM9's frozen students and the hash of their file."""
    raw = path.read_bytes()
    state = torch.load(path, map_location=device, weights_only=False)
    if state["schema"] != "latent_thought_slot_one_student/v1" or state["sha256"] != digest:
        raise SystemExit("the students are not FM9's on this policy")
    out = {}
    for name, key in (("", "student"), ("_null", "null_student")):
        weights = state[key]
        student = Student(weights["mean"], weights["scale"], weights["net.2.bias"].numel(), state["width"]).to(device)
        student.load_state_dict(weights)
        out[name] = student.eval().requires_grad_(False)
    return out, hashlib.sha256(raw).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--fm8", type=Path, required=True, help="FM8's run directory: its sealed order and what it read")
    ap.add_argument("--fm9", type=Path, required=True, help="FM9's run directory: its students")
    ap.add_argument("--start", type=int, default=28480, help="plan batch to collect from, past FM9's bank")
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--read-chunks", type=int, default=128)
    ap.add_argument("--max-select-chunks", type=int, default=720)
    ap.add_argument("--panel-chunks", type=int, default=32)
    ap.add_argument("--det-sealed", type=int, default=65536)
    ap.add_argument("--det-dev", type=int, default=16384)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM10 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM10 FM9's student and its distillation into mu_proj on fresh sealed prompts, frozen a100. No flow is trained.")
    fm8 = np.load(args.fm8 / "per_prompt.npz")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    sealed = env._pool(corpus.splits["sealed"]).fitting_as_bytes(corpus.seq_len, corpus.slots + env.think_positions)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    students, students_sha = load_students(args.fm9 / "students.pt", digest, device)
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    first = args.start * 64
    if first + args.chunks * PROMPTS > len(plan.indices):
        raise SystemExit("the plan is too short")
    sealed_order = np.random.default_rng(0).permutation(len(sealed))
    dev_order = np.random.default_rng(0).permutation(len(env.dev))
    if not np.array_equal(sealed_order, fm8["sealed_order"]):
        raise SystemExit("the sealed pool is not FM8's")
    # FM8 selected from the head of each order and read its panels from the tail; FM9 read the same prompts.
    spent = len(fm8["sealed_q"])
    panel_tail = len(fm8["panel_sealed_plain"])
    sealed_blocks = fresh_blocks(len(sealed_order), spent, panel_tail, {"select": args.max_select_chunks * PROMPTS, "panel": args.panel_chunks * PROMPTS, "det": args.det_sealed})
    dev_blocks = fresh_blocks(len(dev_order), 0, panel_tail, {"panel": args.panel_chunks * PROMPTS, "det": args.det_dev})

    class Collecting:
        """The ``std`` that keeps slot 1's rows, and a few rows of each other state it is called on: the slots that share
        slot 1's compressed position, the later slots, and answer steps still inside their row's horizon."""

        def __init__(self, horizon):
            self.calls, self.slot, self.near, self.far, self.answer = 0, None, [], [], []
            self.horizon = horizon[KEPT.to(horizon.device)]

        def __call__(self, h):
            kept = h[KEPT.to(h.device)]
            if self.calls == SLOT:
                self.slot = h.clone()
            elif self.calls < NEAR:
                self.near.append(kept.half())
            elif self.calls < THINK:
                self.far.append(kept.half())
            else:
                self.answer.append(kept[self.calls - THINK < self.horizon].half())
            self.calls += 1
            return std(h)

        def sets(self):
            return {"near": torch.cat(self.near), "far": torch.cat(self.far), "answer": torch.cat(self.answer)}

    class Watching:
        """The ``std`` that hands a readout each state it is called on, before the draw it scales."""

        def __init__(self):
            self.states = []

        def __call__(self, h):
            self.states[:] = [h]
            return std(h)

    def rollout(prompts, seed, lattice=None, **kw):
        lattice = env.answer_lattice(prompts, ROWS, device) if lattice is None else lattice
        ro = env.rollout(actor, decoder, prompts, group=ROWS, horizon=lattice.horizon, generator=torch.Generator(device=device).manual_seed(seed), **{"std": std, **kw})
        return ro, lattice

    def read(prompts, seed, lattice=None, **kw):
        ro, lattice = rollout(prompts, seed, lattice, **kw)
        return expected_exact_match(decoder(ro.latents).float().log_softmax(-1), ro.valid, lattice).double().clamp(0, 1).view(PROMPTS, ROWS).mean(1).cpu()

    plain_head = {k: v.clone() for k, v in actor.mu_proj.state_dict().items()}
    frozen_head = copy.deepcopy(actor.mu_proj).eval().requires_grad_(False)

    slot_rows, collected = [], []
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            lattice = env.answer_lattice(prompts, ROWS, device)
            seen = Collecting(lattice.horizon)
            rollout(prompts, SEED_DOMAIN + c * 64, lattice, std=seen)
            slot_rows.append(seen.slot.float())
            collected.append(seen.sets())
            events.progress("collect", c + 1, time.perf_counter() - started, args.chunks)
    fit_chunks = args.chunks - HELD_CHUNKS
    held = {name: torch.cat([c[name] for c in collected[fit_chunks:]]) for name in ("near", "far", "answer")}
    fit_anchors = {name: torch.cat([c[name] for c in collected[:fit_chunks]]) for name in ("near", "far", "answer")}
    del collected
    fit_slot, held_slot = torch.cat(slot_rows[:fit_chunks]), torch.cat(slot_rows[fit_chunks:])
    collect_seconds = time.perf_counter() - started

    heads, fit = {}, {}
    for suffix in ("", "_null"):
        with torch.no_grad():
            shift = per_row(students[suffix](fit_slot), READ_NORM)
            held_shift = per_row(students[suffix](held_slot), READ_NORM)
        actor.mu_proj.load_state_dict(plain_head)

        def log(step, on, off, suffix=suffix):
            events.writer.add_scalar(f"distill{suffix}/slot_loss", on, step)
            events.writer.add_scalar(f"distill{suffix}/anchor_loss", off, step)
        heads[suffix] = distill_mean(actor.mu_proj, std, fit_slot, shift, fit_anchors, torch.Generator(device=device).manual_seed(SEED_DOMAIN - 2), log=log)
        fit[f"mean{suffix}"] = distill_report(actor.mu_proj, frozen_head, std, held_slot, held_shift, held)
        events.progress(f"distill{suffix}", 1, time.perf_counter() - started, 1)
    torch.save({"schema": SCHEMA, "sha256": digest, "students_sha256": students_sha, "mean": heads[""], "null_mean": heads["_null"]}, args.out / "heads.pt")
    actor.mu_proj.load_state_dict(plain_head)
    actor.requires_grad_(False)
    fit_seconds = time.perf_counter() - started - collect_seconds

    def head_for(cell):
        actor.mu_proj.load_state_dict(heads["_null" if cell.endswith("_null") else ""] if cell.startswith("mean") else plain_head)

    tally = {cell: {} for cell in ("mean", "mean_null")}

    def add(cell, name, values):
        total = tally[cell].setdefault(name, [0.0, 0])
        total[0] += float(values.double().sum())
        total[1] += len(values)

    def tallied(cell, prompts, seed):
        """A mean cell's read, its draws untouched, adding how far the head moved at the states this very rollout reached:
        off the fit's support, after slot 0's move and slot 1's shift, on sealed prompts."""
        lattice = env.answer_lattice(prompts, ROWS, device)
        seen = Collecting(lattice.horizon)
        q = read(prompts, seed, lattice, std=seen)
        moved = noise_units(actor.mu_proj, frozen_head, std, seen.slot.float())
        unit = F.normalize(students["_null" if cell.endswith("_null") else ""](seen.slot.float()), dim=-1)
        add(cell, "dose", (moved * unit).sum(-1))
        add(cell, "cosine", F.cosine_similarity(moved, unit, dim=-1))
        add(cell, "size2", moved.square().sum(-1))
        add(cell, "slot0_2", noise_units(actor.mu_proj, frozen_head, std, seen.near[0].float()).square().sum(-1))
        for name, h in seen.sets().items():
            add(cell, f"{name}_2", noise_units(actor.mu_proj, frozen_head, std, h.float()).square().sum(-1))
        return q

    def cell_read(cell, prompts, seed, tally_mean=False):
        head_for(cell)
        if tally_mean and cell.startswith("mean"):
            return tallied(cell, prompts, seed)
        if cell.startswith("student"):
            student = students["_null" if cell.endswith("_null") else ""]
            seen = Watching()
            return read(prompts, seed, std=seen, noise_map=slot_map(lambda h: per_row(student(h), READ_NORM), seen.states))
        return read(prompts, seed)

    parity = {}
    with torch.no_grad():
        q = []
        wanted = args.read_chunks * PROMPTS
        head_for("plain")
        start, stop = sealed_blocks["select"]
        for c in range(args.max_select_chunks):  # until enough q_mid prompts, in the fresh block only
            prompts = sealed.select(sealed_order[start + c * PROMPTS:start + (c + 1) * PROMPTS])
            q.append(read(prompts, SEED_DOMAIN + 2**23 + c * 64))
            events.progress("selection", c + 1, time.perf_counter() - started, args.max_select_chunks)
            if len(q_mid_rows(torch.cat(q).double().numpy(), wanted)) == wanted:
                break
        q = torch.cat(q).double().numpy()
        chosen = q_mid_rows(q, wanted)
        read_chunks = len(chosen) // PROMPTS
        chosen = chosen[:read_chunks * PROMPTS]
        modules = np.array([sealed.modules[i] for i in sealed_order[start + chosen]])

        reads = {cell: [] for cell in READ_CELLS}
        for b in range(read_chunks):
            prompts = sealed.select(sealed_order[start + chosen[b * PROMPTS:(b + 1) * PROMPTS]])
            seed = SEED_DOMAIN + 2**25 + b * 64
            for cell in READ_CELLS:
                reads[cell].append(cell_read(cell, prompts, seed, tally_mean=True))
            if b == 0:  # the replayed graph must read the fitted weights: slot 1's mean in the run against the head on its own state
                for suffix in ("", "_null"):
                    head_for(f"mean{suffix}")
                    lattice = env.answer_lattice(prompts, ROWS, device)
                    seen = Collecting(lattice.horizon)
                    ro, _ = rollout(prompts, seed, lattice, std=seen)
                    parity[f"mean{suffix}"] = float((ro.think_means[:, SLOT].float() - actor.mu_proj(seen.slot.float(), None, False).float()).abs().max())
                    if parity[f"mean{suffix}"] > 1e-3:
                        raise SystemExit("the rollout's graph does not read the fitted head")
            events.progress("read", b + 1, time.perf_counter() - started, read_chunks)
        reads = {cell: torch.cat(v).numpy() for cell, v in reads.items()}
        head_for("plain")
        repeat = read(sealed.select(sealed_order[start + chosen[:PROMPTS]]), SEED_DOMAIN + 2**25).numpy()
        plain_repeat = float(np.abs(repeat - reads["plain"][:PROMPTS]).max())

        panels, dets = {}, {}
        for split, pool, order, blocks, base in (("sealed", sealed, sealed_order, sealed_blocks, 0), ("dev", env.dev, dev_order, dev_blocks, args.panel_chunks)):
            start_panel = blocks["panel"][0]
            panel = {cell: [] for cell in PANEL_CELLS}
            for b in range(args.panel_chunks):
                prompts = pool.select(order[start_panel + b * PROMPTS:start_panel + (b + 1) * PROMPTS])
                for cell in PANEL_CELLS:
                    panel[cell].append(cell_read(cell, prompts, SEED_DOMAIN + 2**24 + (b + base) * 64))
                events.progress(f"{split}_panel", b + 1, time.perf_counter() - started, args.panel_chunks)
            panels[split] = {cell: torch.cat(v).numpy() for cell, v in panel.items()}
            det_start, det_stop = blocks["det"]
            det = {cell: [] for cell in PANEL_CELLS}
            for b, s in enumerate(range(det_start, det_stop, DET_BATCH)):
                prompts = pool.select(order[s:min(s + DET_BATCH, det_stop)])
                for cell in PANEL_CELLS:
                    head_for(cell)
                    det[cell].append(env.rollout(actor, decoder, prompts, std=std, thought_noise=False, answer_noise=False,
                                                 generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN + 2**26 + b)).rewards.float().cpu())
                events.progress(f"{split}_det", b + 1, time.perf_counter() - started, (det_stop - det_start) // DET_BATCH)
            dets[split] = {cell: torch.cat(v).numpy() for cell, v in det.items()}
        head_for("plain")

    in_situ = {cell: {name: (total / n) ** (.5 if name.endswith(("2", "size2")) else 1) for name, (total, n) in t.items()} for cell, t in tally.items()}
    gate = {cell: bool(t["dose"] >= GATE_DOSE and all(t[f"{name}_2"] <= GATE_OFF for name in ("near", "far", "answer"))) for cell, t in in_situ.items()}
    rng = np.random.default_rng(0)
    groups = strata(modules)

    def effect(name):
        return reads[name] - reads[f"{name}_null"]

    def on(group):
        keep = groups[group]
        return {"prompts": int(keep.sum()),
                "student_minus_null": paired(reads["student"][keep], reads["student_null"][keep], rng),
                "mean_minus_null": paired(reads["mean"][keep], reads["mean_null"][keep], rng),
                "student_minus_plain": paired(reads["student"][keep], reads["plain"][keep], rng),
                "mean_minus_plain": paired(reads["mean"][keep], reads["plain"][keep], rng),
                "mean_minus_student_raw": paired(reads["mean"][keep], reads["student"][keep], rng),
                "mean_share_of_student": ratio_interval(effect("mean")[keep], effect("student")[keep], rng)}

    summary = {"schema": SCHEMA, "sha256": digest, "students_sha256": students_sha, "iteration": iteration, "plan_start": args.start, "collect_chunks": args.chunks,
               "slot": SLOT, "fresh_sealed_blocks": {k: list(map(int, v)) for k, v in sealed_blocks.items()}, "dev_blocks": {k: list(map(int, v)) for k, v in dev_blocks.items()},
               "selected_prompts": int(len(q)), "q_mid_share": float(((q >= .01) & (q < .99)).mean()), "read_prompts": int(len(chosen)), "plain_q_mid": float(reads["plain"].mean()),
               "plain_repeat_max_abs": plain_repeat, "slot_mean_parity_max_abs": parity, "fit_held_out_train": fit, "in_situ_sealed": in_situ, "gate": gate, "collect_seconds": collect_seconds, "fit_seconds": fit_seconds,
               "q_mid": {group: on(group) for group in groups},
               "panels": {split: {"plain": float(p["plain"].mean()), "mean_minus_plain": paired(p["mean"], p["plain"], rng), "mean_minus_null": paired(p["mean"], p["mean_null"], rng),
                                  "null_minus_plain": paired(p["mean_null"], p["plain"], rng)} for split, p in panels.items()},
               "det": {split: {"prompts": int(len(d["plain"])), "plain": float(d["plain"].mean()), "mean_minus_plain": paired(d["mean"], d["plain"], rng), "mean_minus_null": paired(d["mean"], d["mean_null"], rng),
                               "changed_share": float((d["mean"] != d["plain"]).mean())} for split, d in dets.items()},
               "by_module": {str(m): {"prompts": int((modules == m).sum()), "student": float(effect("student")[modules == m].mean()), "mean": float(effect("mean")[modules == m].mean())} for m in sorted(set(modules))},
               "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", selection_q=q, chosen=chosen, modules=modules, **{f"read_{k}": v for k, v in reads.items()},
                        **{f"panel_{s}_{k}": v for s, p in panels.items() for k, v in p.items()}, **{f"det_{s}_{k}": v for s, d in dets.items() for k, v in d.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
