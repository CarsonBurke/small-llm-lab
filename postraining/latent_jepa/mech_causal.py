"""C1, subspace interchange with exact counterfactuals, for the thought-mechanism
study (docs/latent_jepa_thought_mechanism_plan_20261029.md §5.3 C1, §5.3a).

Per pre-registered spec (``--spec``, a JSON list), on each checkpoint:

- **Recipients and donors** are the dev prompts of the spec's module after the
  capture's 512 (``mech_capture``'s bench and extra rows, which fit the
  subspaces), that the checkpoint answers correctly in the deterministic run.
  Each recipient gets one donor that ``mech_counterfactual.eligible`` admits
  (the swapped variable differs and every category is a distinct answer), and
  one ``same_value`` donor (the variable equal, the answers different).
- **The subspace U** (rank r) is fit on the capture's rows of this checkpoint
  only, never against a counterfactual. A multinomial logistic probe of the
  spec's target at the spec's cell (``mech_probes.fit_logistic``, the spec's
  L2), mapped back to raw coordinates (W / sd), centred over classes; U is its
  top-r left singular vectors.
- **The site** is a slot s and a layer: ``z`` (the thought latent fed at slot
  s) or a ``mech_capture.LAYER_NAMES`` layer of the state that consumes it.
  Each condition adds a per-recipient delta there, and everything after it is
  recomputed (``mech_rollout.think_rollout``):
  - ``none``: zero, the recipients' own batch (its "unchanged" rate is the
    reproduction of the clean answers in a different batch composition);
  - ``probe``: U Uᵀ (x_d − x);
  - ``random``: R Rᵀ (x_d − x), R a random orthonormal r-frame per recipient;
  - ``matched``: a random unit direction scaled to ‖U Uᵀ (x_d − x)‖;
  - ``complement``: (I − U Uᵀ)(x_d − x);
  - ``whole``: x_d − x (the bound);
  - ``same_value``: U Uᵀ (x_s − x) from the same-value donor (must leave the
    answer unchanged).
- **Outcomes** are classified against every interchange of the module, plus
  "unchanged" and "donor" (``mech_counterfactual.classify``, exact string
  match, the grader's rule).
- **Primary contrasts** (specs marked ``primary``, on ``--primary`` labels):
  the exact-counterfactual rate under ``probe`` against ``random`` and against
  ``matched``. Exact McNemar, Holm over the job's whole primary family.

Fail closed: the hook-free ``think_rollout`` must reproduce ``env.rollout``'s
deterministic answers exactly, with thought means within 1e-5. The capture's
first 512 prompts per module must be the capture's own prompts, so recipients
never overlap the probe-fitting rows. No model runs on CPU here, and nothing
is trained: the only fitted object is the probe, on frozen captured states.

Outputs (``--out-dir`` must not exist): ``outcomes.parquet`` (one row per
recipient and condition), ``summary.json`` (rates, contrasts, Holm),
``subspaces.npz``, the spec copy, a source copy and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import mech_counterfactual as CF
from . import mech_probes as MP
from . import mech_stats as ST
from . import mech_variables as MV
from .env import TextEnv, load_pretrained
from .mech_capture import LAYER_NAMES
from .mech_rollout import think_rollout
from .runs import load_parent, sha256_file
from .think_necessity import policy_at

SCHEMA = "latent_jepa_mech_causal_c1/v1"
CAPTURE_PER_MODULE = 512
CONDITIONS = ("none", "probe", "random", "matched", "complement", "whole", "same_value")
CONTROLS = ("random", "matched")
MIN_CLASS = 5


def spec_seed(seed: int, *parts: str) -> int:
    return int(hashlib.sha256("|".join([str(seed), *parts]).encode()).hexdigest()[:15], 16)


def validate_spec(specs: list[dict], slots: int) -> None:
    ids = [s["id"] for s in specs]
    if len(set(ids)) != len(ids):
        raise SystemExit("spec ids are unique")
    for s in specs:
        if s["module"] not in CF.INTERCHANGES or s["variable"] not in CF.INTERCHANGES[s["module"]]:
            raise SystemExit(f"{s['id']}: no interchange for {s['module']} {s['variable']}")
        if not 0 <= s["slot"] < slots or s["layer"] not in ("z", *LAYER_NAMES):
            raise SystemExit(f"{s['id']}: the site is a slot and z or a captured layer")
        if s["rank"] < 1 or s["l2"] <= 0:
            raise SystemExit(f"{s['id']}: rank >= 1, l2 > 0")


def fit_subspace(capture: Path, label: str, prompts: pd.DataFrame, spec: dict, columns: list[str]) -> dict:
    """The probe's top-r raw-coordinate subspace at the spec's cell, from the
    capture rows of this checkpoint."""
    rows = np.flatnonzero(prompts.module.to_numpy() == spec["module"])
    problems = [MV.parse(spec["module"], q) for q in prompts.question.to_numpy()[rows]]
    y_all = np.array([-1 if (v := MP.targets(p)[spec["target"]]) is None or v < 0 else v for p in problems])
    classes, counts = np.unique(y_all[y_all >= 0], return_counts=True)
    ok = classes[counts >= MIN_CLASS]
    keep = np.isin(y_all, ok)
    if len(ok) < 2:
        raise SystemExit(f"{spec['id']}: fewer than two classes of {spec['target']}")
    remap = {c: i for i, c in enumerate(ok)}
    y = torch.as_tensor([remap[c] for c in y_all[keep]])
    store = capture / label
    if spec["layer"] == "z":
        x = np.load(store / "thoughts.npy", mmap_mode="r")[rows[keep], spec["slot"]]
    else:
        x = np.load(store / "resid.npy", mmap_mode="r")[rows[keep], columns.index(f"slot{spec['slot']}"),
                                                         LAYER_NAMES.index(spec["layer"])]
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))[None]
    mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True).clamp(min=1e-6)
    w, gnorm = MP.fit_logistic((x - mu) / sd, y, len(ok), torch.tensor([spec["l2"]]))
    raw = w[0, :-1] / sd[0, 0][:, None]  # (D, C): logits = raw^T x + const
    raw = raw - raw.mean(1, keepdim=True)
    u, sv, _ = torch.linalg.svd(raw, full_matrices=False)
    r = spec["rank"]
    if r > int((sv > sv[0] * 1e-6).sum()):
        raise SystemExit(f"{spec['id']}: rank {r} exceeds the probe's weight rank")
    train_acc = float((MP.predict(w, (x - mu) / sd)[0] == y).float().mean())
    return {"U": u[:, :r].contiguous(), "singular_values": sv.numpy(), "n_fit": int(keep.sum()),
            "classes": len(ok), "grad_norm": float(gnorm[0]), "fit_accuracy": train_acc}


def random_frames(n: int, d: int, r: int, gen: torch.Generator) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(n, d, r, generator=gen))
    return q


def deltas(x: torch.Tensor, xd: torch.Tensor, xs: torch.Tensor, u: torch.Tensor, gen: torch.Generator) -> dict:
    """Each condition's (N, D) delta at the site."""
    diff = xd - x
    proj = diff @ u @ u.T
    frames = random_frames(len(x), x.shape[1], u.shape[1], gen)
    rand = torch.einsum("nd,ndr,ner->ne", diff, frames, frames)
    v = torch.randn(x.shape, generator=gen)
    matched = v / v.norm(dim=1, keepdim=True) * proj.norm(dim=1, keepdim=True)
    return {"none": torch.zeros_like(x), "probe": proj, "random": rand, "matched": matched, "complement": diff - proj, "whole": diff,
            "same_value": (xs - x) @ u @ u.T}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path, or label=parent")
    ap.add_argument("--primary", nargs="+", required=True, help="labels whose primary specs form the Holm family")
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    checkpoints = [tuple(c.split("=", 1)) for c in args.checkpoint]
    if any(len(c) != 2 for c in checkpoints) or len({c[0] for c in checkpoints}) != len(checkpoints):
        ap.error("--checkpoint takes distinct label=path pairs")
    if not set(args.primary) <= {c[0] for c in checkpoints}:
        ap.error("--primary names checkpoints")
    specs = json.loads(args.spec.read_text())
    validate_spec(specs, args.think_slots)
    capture_manifest = json.loads((args.capture / "manifest.json").read_text())
    for label, _ in checkpoints:
        if label not in capture_manifest["checkpoints"]:
            raise SystemExit(f"{label}: not in the capture (its subspaces come from there)")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # rl.py's actor precision
    torch.backends.cudnn.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).parent, args.out_dir / "source" / "latent_jepa",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(args.spec, args.out_dir / "spec.json")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    if pre.digest != capture_manifest["pretrain"]["sha256"]:
        raise SystemExit("--pretrain is not the capture's")
    corpus = pre.env.corpus
    slots = args.think_slots
    env = TextEnv(corpus, pre.env.max_answer, think=slots)
    dev = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, env.slots)
    full = dev.panel(len(dev), 0)  # every dev prompt, in each module's capture permutation
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    columns = capture_manifest["columns"]
    modules = sorted({s["module"] for s in specs})
    pool_idx, problems = [], {}
    fmods = np.asarray(full.modules)
    for m in modules:
        rows = np.flatnonzero(fmods == m)
        captured = prompts[prompts.module == m].sort_values("module_rank").question.tolist()
        if len(captured) != CAPTURE_PER_MODULE or [full.questions[i] for i in rows[:CAPTURE_PER_MODULE]] != captured:
            raise SystemExit(f"{m}: the dev permutation's first {CAPTURE_PER_MODULE} are not the capture's prompts")
        pool_idx += rows[CAPTURE_PER_MODULE:].tolist()
    pool = full.select(pool_idx)
    problems = [MV.parse(m, q) for m, q in zip(pool.modules, pool.questions)]
    if any(p.answer != a for p, a in zip(problems, pool.answers)):
        raise SystemExit("a recipient parse disagrees with its gold answer")
    pmods = np.asarray(pool.modules)

    manifest = {"schema": SCHEMA, "argv": sys.argv, "pretrain": {"path": str(args.pretrain), "sha256": pre.digest},
                "capture": {"path": str(args.capture), "manifest_sha256": sha256_file(args.capture / "manifest.json")},
                "spec_sha256": sha256_file(args.spec), "corpus": corpus.contract(), "seed": args.seed,
                "pool": {m: int((pmods == m).sum()) for m in modules}, "checkpoints": {}}
    records, summary, subspaces = [], {"specs": {}, "primary": []}, {}
    for label, path in checkpoints:
        if path != "parent":
            load_parent(Path(path))
        actor, std, decoder, ck_slots, _decode_sample, iteration, digest = policy_at(pre, label, path, args, device)
        if ck_slots != slots:
            raise SystemExit(f"{label}: {ck_slots} thinking slots, not {slots}")
        if digest != capture_manifest["checkpoints"][label]["sha256"]:
            raise SystemExit(f"{label}: not the checkpoint the capture recorded")
        # Parity, fail closed: the intervention rollout with no intervention is env.rollout's det run.
        det = env.rollout(actor, decoder, pool)
        clean = think_rollout(actor, decoder, pool, slots=slots, max_answer=env.max_answer, record=True)
        mismatch = sum(a != b for a, b in zip(det.answers, clean["answers"]))
        mean_err = float((det.think_means - clean["thought_means"]).abs().max())
        if mismatch or mean_err > 1e-5:
            raise SystemExit(f"{label}: think_rollout differs from env.rollout ({mismatch} answers, "
                             f"thought means {mean_err:.3g})")
        correct = np.array([a == g for a, g in zip(clean["answers"], pool.answers)])
        report = {"path": path, "sha256": digest, "iteration": iteration,
                  "parity": {"answer_mismatches": mismatch, "thought_mean_max_abs": mean_err},
                  "clean_correct": {m: int(correct[pmods == m].sum()) for m in modules}, "specs": {}}
        for spec in specs:
            sid = spec["id"]
            gen = torch.Generator().manual_seed(spec_seed(args.seed, label, sid, "deltas"))
            rng = np.random.default_rng(spec_seed(args.seed, label, sid, "pairs"))
            cand = np.flatnonzero((pmods == spec["module"]) & correct)
            cp = [problems[i] for i in cand]
            donor = CF.pair(cp, cp, spec["variable"], rng)
            same = CF.pair(cp, cp, spec["variable"], rng, rule=CF.same_value)
            keep = (donor >= 0) & (same >= 0)
            rec, don, sam = cand[keep], cand[donor[keep]], cand[same[keep]]
            sub = fit_subspace(args.capture, label, prompts, spec, columns)
            subspaces[f"{label}/{sid}"] = sub["U"].numpy()
            u = sub["U"]
            if spec["layer"] == "z":
                site = clean["thoughts"][:, spec["slot"]].float().cpu()
            else:
                site = clean["recorded"][:, spec["slot"], LAYER_NAMES.index(spec["layer"])].float().cpu()
            d = deltas(site[rec], site[don], site[sam], u, gen)
            part = pool.select(rec)
            preds = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, don)]
            preds_same = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, sam)]
            report["specs"][sid] = {"recipients": len(rec), "candidates": len(cand),
                                    "no_donor": int((donor < 0).sum()), "no_same_value_donor": int((same < 0).sum()),
                                    **{k: v for k, v in sub.items() if k not in ("U", "singular_values")},
                                    "delta_norms": {c: float(v.norm(dim=1).mean()) for c, v in d.items()},
                                    "site_norm": float(site[rec].norm(dim=1).mean())}
            for cond in CONDITIONS:
                delta = d[cond].to(device)
                if spec["layer"] == "z":
                    forced = clean["thoughts"][torch.as_tensor(rec, device=device)].clone()
                    forced[:, spec["slot"]] += delta
                    override = torch.arange(slots, device=device) == spec["slot"]
                    out = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                        think_forced=forced, think_override=override)
                else:
                    out = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                        residual_patch=(LAYER_NAMES.index(spec["layer"]), spec["slot"],
                                                        lambda x, delta=delta: x + delta))
                cats = preds_same if cond == "same_value" else preds
                for i, (a, pr) in enumerate(zip(out["answers"], cats)):
                    records.append({"checkpoint": label, "spec": sid, "condition": cond,
                                    "recipient": pool.questions[rec[i]],
                                    "donor": pool.questions[(sam if cond == "same_value" else don)[i]],
                                    "answer": a, **{f"is_{k}": v for k, v in
                                                    CF.classify(a, pr, lambda x, y: x == y).items()},
                                    **{f"pred_{k}": v for k, v in pr.items()}})
            print(f"{label} {sid}: {len(rec)} recipients ({len(cand)} correct)", flush=True)
        manifest["checkpoints"][label] = report
        del actor, std, decoder, det, clean
        torch.cuda.empty_cache()

    frame = pd.DataFrame(records)
    frame.to_parquet(args.out_dir / "outcomes.parquet")
    np.savez(args.out_dir / "subspaces.npz", **subspaces)
    rng = np.random.default_rng(args.seed)
    for (label, sid), g in frame.groupby(["checkpoint", "spec"], sort=True):
        spec = next(s for s in specs if s["id"] == sid)
        target = f"is_cf_{spec['variable']}"
        by = {c: g[g.condition == c].reset_index(drop=True) for c in CONDITIONS}
        cats = [c for c in g.columns if c.startswith("is_")]
        entry = {"rates": {c: {k: float(by[c][k].mean()) for k in cats if by[c][k].notna().all()}
                           for c in CONDITIONS}, "n": len(by["probe"]), "contrasts": {}}
        for ctl in CONTROLS:
            a, b = by["probe"][target].to_numpy(), by[ctl][target].to_numpy()
            test = ST.mcnemar(a, b)
            test["ci95"] = ST.bootstrap_difference(a, b, np.zeros(len(a)), rng)
            entry["contrasts"][ctl] = test
            if spec.get("primary") and label in args.primary:
                summary["primary"].append({"checkpoint": label, "spec": sid, "control": ctl, "p": test["p"]})
        unchanged = by["same_value"]["is_unchanged"].to_numpy()
        entry["same_value_unchanged"] = float(unchanged.mean())
        entry["none_unchanged"] = float(by["none"]["is_unchanged"].mean())
        summary["specs"][f"{label}/{sid}"] = entry
    adjusted, reject = ST.holm([c["p"] for c in summary["primary"]])
    for c, p, r in zip(summary["primary"], adjusted, reject):
        c["p_holm"], c["reject"] = p, r
    for key, entry in summary["specs"].items():
        label, sid = key.split("/", 1)
        entry["beats_both_controls_under_holm"] = all(any(c["spec"] == sid and c["checkpoint"] == label and c["control"] == ctl and
                                     c["reject"] and entry["contrasts"][ctl]["difference"] > 0
                                     for c in summary["primary"]) for ctl in CONTROLS)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest["sha256"] = {str(p.relative_to(args.out_dir)): sha256_file(p)
                          for p in sorted(args.out_dir.rglob("*")) if p.is_file()}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
