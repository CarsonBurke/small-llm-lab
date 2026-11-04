"""FM9: is FM8's slot 1 readout limited by its bank's size, and can a small head on the row's own state replace the bank
(CUDA; queue through mlq)?

Frozen K = 100 policy. The bank is FM8's, rebuilt from the same plan batches, seeds and permutation draws. Its rows'
slot 1 states are kept, 32 per prompt, and each gets the readout's direction from the bank's other three chunk folds:
cross-fit, so a row never looks itself up. A student MLP is fit to those directions by cosine on three folds and stopped
on the fourth; the null student is the same fit, from the same initial weights, to the null bank's directions. At
inference it is one 128 x 1024 x 64 product per row at slot 1, against a 64-nearest search over 7680 states. Reads are
FM8's 1024 sealed q_mid prompts and its unselected sealed and dev panels, on FM8's seeds, so plain and row8 repeat FM8's
reads. Reading rule: NOTES.md 2026-11-02."""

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
from .thought_early_transfer import FOLDS, ratio_interval
from .thought_signal_budget import NEIGHBOURS, PROMPTS, positive_scale, weighted_sum
from .thought_slot_one_dev import SEED_DOMAIN as FM8_SEEDS, nearest, nearest_mean
from .thought_slot_one_readout import SLOT, per_row, slot_map
from .tl0_probe import GROUP, POSITIONS, ROWS, THINK
from .tl1_probe import permuted

SCHEMA = "latent_thought_slot_one_student/v1"
SEED_DOMAIN = 0x7F9 << 40
GROUPS = ROWS // GROUP
READ_NORM = 8.0
KEPT_ROWS = 32  # per prompt, for the student's data
BANKS = {"bank_quarter": 1 / 4, "bank_half": 1 / 2, "bank_three": 3 / 4}  # nested random banks, by prompt; three is the student teacher's size
WIDTH = 1024
PANEL_CELLS = ("plain", "row8", "student")


class Student(torch.nn.Module):
    """A direction for slot 1's draw from the row's state: standardized, one hidden layer."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor, out: int, width: int = WIDTH):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float())
        self.net = torch.nn.Sequential(torch.nn.Linear(len(mean), width), torch.nn.GELU(), torch.nn.Linear(width, out))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net((h.float() - self.mean) / self.scale)


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - mean cosine between rows; a zero target row counts as orthogonal."""
    return 1 - torch.nn.functional.cosine_similarity(pred, target, dim=-1, eps=1e-12).mean()


def fit_student(x: torch.Tensor, t: torch.Tensor, train: torch.Tensor, val: torch.Tensor, generator: torch.Generator,
                epochs: int = 40, batch: int = 4096, lr: float = 1e-3, weight_decay: float = 1e-2, log=None) -> tuple[Student, list[float]]:
    """A student fit on rows ``train``, kept at its best held-out cosine on rows ``val``; the per-epoch held-out cosines."""
    fit = x[train].float()
    student = Student(fit.mean(0), fit.std(0).clamp(min=1e-6), t.shape[-1]).to(x.device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    best, state, curve = -2.0, None, []
    for epoch in range(epochs):
        order = train[torch.randperm(len(train), generator=generator, device=train.device)]
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            loss = cosine_loss(student(x[rows]), t[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            held = 1 - float(cosine_loss(student(x[val]), t[val]))
        curve.append(held)
        if log is not None:
            log(epoch, held, loss.item())
        if held > best:
            best, state = held, {k: v.clone() for k, v in student.state_dict().items()}
    student.load_state_dict(state)
    return student, curve


def cross_fit_targets(h: torch.Tensor, row_prompt: torch.Tensor, prompt_fold: torch.Tensor, bank: torch.Tensor, total: torch.Tensor,
                      mass: torch.Tensor, k: int = NEIGHBOURS, folds: int = FOLDS, block: int = 8192) -> torch.Tensor:
    """(R, d): each row's readout from the bank prompts outside its own prompt's fold."""
    out = torch.empty(len(h), total.shape[-1], device=h.device)
    row_fold = prompt_fold[row_prompt]
    for fold in range(folds):
        other = torch.nonzero(prompt_fold != fold).squeeze(1)
        for rows in torch.nonzero(row_fold == fold).squeeze(1).split(block):
            out[rows] = nearest_mean(other[nearest(h[rows], bank[other], k)], total, mass)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--fm8", type=Path, required=True, help="FM8's run directory: its sealed panel and order")
    ap.add_argument("--start", type=int, default=28240)
    ap.add_argument("--chunks", type=int, default=240)
    ap.add_argument("--panel-chunks", type=int, default=16)
    ap.add_argument("--think-slots", type=int, default=THINK)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("FM9 requires CUDA; no CPU fallback")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.perf_counter()
    events = DiagnosticEvents(args.out, "FM9 slot 1 bank size and student head, frozen a100; the student curve is its held-out cosine. NOTES.md 2026-11-02.")
    fm8 = np.load(args.fm8 / "per_prompt.npz")
    fm8_summary = json.loads((args.fm8 / "summary.json").read_text())
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=THINK, think_positions=POSITIONS, static_kv=True)
    sealed = env._pool(corpus.splits["sealed"]).fitting_as_bytes(corpus.seq_len, corpus.slots + env.think_positions)
    actor, std, decoder, _, _, iteration, digest = policy_at(pre, "a100", args.a100, args, device)
    if digest != fm8_summary["sha256"] or args.start != fm8_summary["plan_start"]:
        raise SystemExit("not FM8's policy or bank")
    plan = make_plan(TextEnv(corpus, pre.env.max_answer).train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    contract = torch.load(args.a100, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != contract["order_sha256"]:
        raise SystemExit("the plan is not the one a100 trained on")
    first = args.start * 64
    sealed_order = np.random.default_rng(0).permutation(len(sealed))
    dev_order = np.random.default_rng(0).permutation(len(env.dev))
    if not np.array_equal(sealed_order, fm8["sealed_order"]):
        raise SystemExit("the sealed pool is not FM8's")
    chosen = fm8["chosen"]
    read_chunks = len(chosen) // PROMPTS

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

    kept = torch.linspace(0, ROWS - 1, KEPT_ROWS, device=device).round().long()
    totals, null_totals, masses, h_means, h_rows = [], [], [], [], []
    shuffle = torch.Generator(device=device).manual_seed(FM8_SEEDS - 1)  # FM8's permutation draws, in FM8's order
    with torch.no_grad():
        for c in range(args.chunks):
            prompts = env.train.select(plan.indices[first + c * PROMPTS:first + (c + 1) * PROMPTS])
            recording = Recording()
            ro, q = run(prompts, FM8_SEEDS + c * 64, recording)
            y = ro.think_noise.view(PROMPTS, GROUPS, GROUP, THINK, -1).float()[:, :, :, SLOT:SLOT + 1]
            a = GROUP * maxrl_coefficients(q.reshape(-1), GROUP).actor.view(PROMPTS, GROUPS, GROUP)
            draw = permuted(a.reshape(-1, GROUP), shuffle).view_as(a)
            totals.append(weighted_sum(y, a).sum(1)[:, 0].float())
            null_totals.append(weighted_sum(y, draw).sum(1)[:, 0].float())
            masses.append(positive_scale(a).sum(1).float())
            state = recording.state.float().view(PROMPTS, ROWS, -1)
            h_means.append(state.mean(1))
            h_rows.append(state[:, kept].half())
            events.progress("bank", c + 1, time.perf_counter() - started, args.chunks)
        bank_h, bank_mass = torch.cat(h_means), torch.cat(masses)
        bank_total = {"": torch.cat(totals), "_null": torch.cat(null_totals)}
        rows_h = torch.cat(h_rows).flatten(0, 1)
        row_prompt = torch.arange(len(bank_h), device=device).repeat_interleave(KEPT_ROWS)
        prompt_fold = (torch.arange(len(bank_h), device=device) // PROMPTS) % FOLDS
        bank_seconds = time.perf_counter() - started
        subsets = {}
        order = torch.randperm(len(bank_h), generator=torch.Generator(device=device).manual_seed(SEED_DOMAIN - 3), device=device)
        for name, share in BANKS.items():
            subsets[name] = order[:int(len(order) * share)]
        targets = {s: cross_fit_targets(rows_h, row_prompt, prompt_fold, bank_h, bank_total[s], bank_mass) for s in ("", "_null")}
    train = torch.nonzero(prompt_fold[row_prompt] != FOLDS - 1).squeeze(1)
    val = torch.nonzero(prompt_fold[row_prompt] == FOLDS - 1).squeeze(1)
    students, curves = {}, {}
    for s in ("", "_null"):
        def log(epoch, held, loss, s=s):
            events.writer.add_scalar(f"student{s}/held_out_cosine", held, epoch)
            events.writer.add_scalar(f"student{s}/last_batch_loss", loss, epoch)
        torch.manual_seed(SEED_DOMAIN - 5)  # the module init draws from the global generator, which nothing else here seeds
        students[s], curves[s] = fit_student(rows_h, targets[s], train, val, torch.Generator(device=device).manual_seed(SEED_DOMAIN - 4), log=log)
        students[s].eval()
        events.progress(f"student{s}", 1, time.perf_counter() - started, 1)
    student_seconds = time.perf_counter() - started - bank_seconds

    def cell_map(name):
        suffix = "_null" if name.endswith("_null") else ""
        base = name.removesuffix("_null")
        if base == "student":
            shift = lambda h: per_row(students[suffix](h), READ_NORM)
        else:
            keep = slice(None) if base == "row8" else subsets[base]
            bank, total, mass = bank_h[keep], bank_total[suffix][keep], bank_mass[keep]
            shift = lambda h: per_row(nearest_mean(nearest(h, bank, NEIGHBOURS), total, mass), READ_NORM)
        seen = Watching()
        return seen, slot_map(shift, seen.states)

    cells = ["plain", *(f"{c}{s}" for c in ("row8", *BANKS, "student") for s in ("", "_null"))]
    reads = {name: [] for name in cells}
    with torch.no_grad():
        for b in range(read_chunks):
            prompts = sealed.select(sealed_order[chosen[b * PROMPTS:(b + 1) * PROMPTS]])
            seed = FM8_SEEDS + 2**25 + b * 64
            for name in cells:
                if name == "plain":
                    reads[name].append(run(prompts, seed)[1].mean(1).cpu())
                else:
                    seen, noise_map = cell_map(name)
                    reads[name].append(run(prompts, seed, recording=seen, noise_map=noise_map)[1].mean(1).cpu())
            events.progress("sealed_read", b + 1, time.perf_counter() - started, read_chunks)
        panels = {}
        for split, pool, order_ in (("sealed", sealed, sealed_order), ("dev", env.dev, dev_order)):
            panel = {name: [] for name in PANEL_CELLS}
            for b in range(args.panel_chunks):  # FM8's unselected panels and seeds
                prompts = pool.select(order_[len(order_) - (b + 1) * PROMPTS:len(order_) - b * PROMPTS])
                seed = FM8_SEEDS + 2**24 + (b + (args.panel_chunks if split == "dev" else 0)) * 64
                for name in PANEL_CELLS:
                    if name == "plain":
                        panel[name].append(run(prompts, seed)[1].mean(1).cpu())
                    else:
                        seen, noise_map = cell_map(name)
                        panel[name].append(run(prompts, seed, recording=seen, noise_map=noise_map)[1].mean(1).cpu())
                events.progress(f"{split}_panel", b + 1, time.perf_counter() - started, args.panel_chunks)
            panels[split] = {name: torch.cat(v).numpy() for name, v in panel.items()}
    reads = {name: torch.cat(v).numpy() for name, v in reads.items()}
    rng = np.random.default_rng(0)

    def effect(k):
        return reads[k] - reads[f"{k}_null"]

    read_modules = fm8["sealed_modules"][chosen]
    student_cosine = {}
    with torch.no_grad():
        for s in ("", "_null"):
            pred = students[s](rows_h[val])
            student_cosine[f"student{s}_to_teacher"] = float(torch.nn.functional.cosine_similarity(pred, targets[s][val], dim=-1).mean())
        student_cosine["student_to_null_teacher"] = float(torch.nn.functional.cosine_similarity(students[""](rows_h[val]), targets["_null"][val], dim=-1).mean())
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "plan_start": args.start, "bank_prompts": int(len(bank_h)), "student_rows": int(len(rows_h)),
               "read_prompts": int(len(chosen)), "slot": SLOT, "bank_seconds": bank_seconds, "student_seconds": student_seconds,
               "plain_q_mid": float(reads["plain"].mean()), "fm8_repeat": {"plain_minus_fm8": float((reads["plain"] - fm8["read_plain"]).mean()),
                                                                          "row8_minus_fm8": float((reads["row8"] - fm8["read_row8"]).mean()),
                                                                          "plain_max_abs": float(np.abs(reads["plain"] - fm8["read_plain"]).max()),
                                                                          "row8_max_abs": float(np.abs(reads["row8"] - fm8["read_row8"]).max()),
                                                                          "panel_sealed_plain_max_abs": float(np.abs(panels["sealed"]["plain"] - fm8["panel_sealed_plain"]).max()),
                                                                          "panel_sealed_row8_max_abs": float(np.abs(panels["sealed"]["row8"] - fm8["panel_sealed_row8"]).max())},
               "minus_null": {k: paired(reads[k], reads[f"{k}_null"], rng) for k in ("row8", *BANKS, "student")},
               "share_of_row8": {k: ratio_interval(effect(k), effect("row8"), rng) for k in (*BANKS, "student")},
               "student_share_of_teacher_size": ratio_interval(effect("student"), effect("bank_three"), rng),
               "student_minus_teacher_size_raw": paired(reads["student"], reads["bank_three"], rng),
               "row8_minus_quarter": paired(effect("row8"), effect("bank_quarter"), rng),
               "student_minus_row8": paired(effect("student"), effect("row8"), rng),
               "student_minus_row8_raw": paired(reads["student"], reads["row8"], rng),
               "q_mid_minus_plain": {k: paired(v, reads["plain"], rng) for k, v in reads.items() if k != "plain"},
               "panels": {split: {"plain": float(p["plain"].mean()), **{f"{k}_minus_plain": paired(p[k], p["plain"], rng) for k in PANEL_CELLS if k != "plain"},
                                  "student_minus_row8": paired(p["student"], p["row8"], rng)} for split, p in panels.items()},
               "student": {"held_out_cosine_curve": curves[""], "null_held_out_cosine_curve": curves["_null"], **student_cosine},
               "by_module": {str(m): {"prompts": int((read_modules == m).sum()), **{k: float(effect(k)[read_modules == m].mean()) for k in ("row8", *BANKS, "student")}}
                             for m in sorted(set(read_modules))},
               "seconds": time.perf_counter() - started, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    np.savez_compressed(args.out / "per_prompt.npz", chosen=chosen, read_modules=read_modules, **{f"read_{k}": v for k, v in reads.items()},
                        **{f"panel_{s}_{k}": v for s, p in panels.items() for k, v in p.items()})
    torch.save({"schema": SCHEMA, "sha256": digest, "student": students[""].state_dict(), "null_student": students["_null"].state_dict(), "width": WIDTH}, args.out / "students.pt")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    events.summary(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
