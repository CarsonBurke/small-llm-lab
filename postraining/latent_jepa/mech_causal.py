"""C1, subspace interchange with exact counterfactuals, for the thought-mechanism
study (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.3 C1, §5.3a).

Per pre-registered spec (``--spec``, ``mech_c1_spec``'s JSON: the Holm family
size, the MDE convention and the specs), on each checkpoint:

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
deterministic answers, thought means and tokens bit for bit in the pool
batch, and each spec's recipient batch, run alone, must give the same
answers. The capture's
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
from .mech_capture import LAYER_NAMES, RECURRENCE_ONLY
from .mech_rollout import think_rollout
from .runs import load_parent, sha256_file
from .think_necessity import policy_at

SCHEMA = "latent_jepa_mech_causal_c1/v1"
CAPTURE_PER_MODULE = 512
CONDITIONS = ("none", "probe", "random", "matched", "complement", "whole", "same_value")
CONTROLS = ("random", "matched")
SPEC_SCHEMA = "latent_jepa_mech_c1_spec/v1"
MIN_CLASS = 5


def spec_seed(seed: int, *parts: str) -> int:
    return int(hashlib.sha256("|".join([str(seed), *parts]).encode()).hexdigest()[:15], 16)


def validate_spec(plan: dict, slots: int, primary_labels: list[str]) -> list[dict]:
    """The pre-registered specs, checked; the Holm family size must equal
    the primary specs times the controls times the primary checkpoints."""
    specs = plan["specs"]
    ids = [s["id"] for s in specs]
    if len(set(ids)) != len(ids):
        raise SystemExit("spec ids are unique")
    for s in specs:
        if s["module"] not in CF.INTERCHANGES or s["variable"] not in CF.INTERCHANGES[s["module"]]:
            raise SystemExit(f"{s['id']}: no interchange for {s['module']} {s['variable']}")
        if not 0 <= s["slot"] < slots or s["layer"] not in ("z", *LAYER_NAMES):
            raise SystemExit(f"{s['id']}: the site is a slot and z or a captured layer")
        if s["slot"] == slots - 1 and s["layer"] in RECURRENCE_ONLY:
            raise SystemExit(f"{s['id']}: {s['layer']} at the last slot reaches nothing")
        if s["rank"] < 1 or s["l2"] <= 0:
            raise SystemExit(f"{s['id']}: rank >= 1, l2 > 0")
        if s.get("primary") and not 0 <= s.get("plausible_effect", -1) <= 1:
            raise SystemExit(f"{s['id']}: a primary spec pre-registers its plausible effect in [0, 1]")
    m = plan.get("mde", {})
    if not (0 <= m.get("p0", -1) < 1 and 0 < m.get("alpha", 0) < 1 and 0 < m.get("power", 0) < 1):
        raise SystemExit("the plan pre-registers the MDE convention (p0, alpha, power)")
    if plan.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"the plan is not a {SPEC_SCHEMA} spec")
    if sorted(plan["primary_labels"]) != sorted(primary_labels) or plan["site_checkpoint"] not in primary_labels:
        raise SystemExit("the plan's primary checkpoints (and its site checkpoint among them) are not --primary")
    if not np.isclose(plan["familywise_alpha"] / max(plan["holm_family"], 1), m["alpha"]):
        raise SystemExit("the MDE level is not the familywise alpha over the Holm family (Holm's first step)")
    family = sum(bool(s.get("primary")) for s in specs) * len(CONTROLS) * len(primary_labels)
    if family != plan["holm_family"]:
        raise SystemExit(f"the specs make a Holm family of {family}, not the pre-registered {plan['holm_family']}")
    return specs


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


def power_label(n: int, plausible_effect: float, convention: dict) -> dict:
    """The pre-registered power rule, from N alone: the MDE (a rate difference
    over the control rate p0) at N, and "underpowered" when the largest
    difference the plausible effect allows, plausible_effect - p0, is below it
    (also at N = 0, where nothing is detectable)."""
    mde = ST.mde(n, convention["p0"], convention["alpha"], convention["power"]) if n else float("nan")
    return {"n": n, "mde": mde, "plausible_effect": plausible_effect,
            "underpowered": not mde <= plausible_effect - convention["p0"]}


def recipient_pool(corpus, slots: int, prompts: pd.DataFrame, modules: list[str]):
    """(episodes, parsed problems) of every dev prompt of ``modules`` after the
    capture's first ``CAPTURE_PER_MODULE`` (checked to be the capture's own,
    so recipients never overlap the probe-fitting rows)."""
    dev = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, slots)
    full = dev.panel(len(dev), 0)  # every dev prompt, in each module's capture permutation
    fmods = np.asarray(full.modules)
    pool_idx = []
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
    return pool, problems


def checked_clean_run(actor, decoder, env, pool, slots: int) -> dict:
    """The hook-free ``think_rollout`` of the pool, recorded, after checking it
    is ``env.rollout``'s deterministic run exactly (fail closed)."""
    det = env.rollout(actor, decoder, pool)
    clean = think_rollout(actor, decoder, pool, slots=slots, max_answer=env.max_answer, record=True)
    mismatch = sum(a != b for a, b in zip(det.answers, clean["answers"]))
    mean_err = float((det.think_means - clean["thought_means"]).abs().max())
    if mismatch or not torch.equal(det.think_means, clean["thought_means"]) or \
            not torch.equal(det.tokens, clean["tokens"]):
        raise SystemExit(f"think_rollout differs from env.rollout ({mismatch} answers, thought means {mean_err:.3g})")
    clean["parity"] = {"answer_mismatches": mismatch, "thought_mean_max_abs": mean_err, "bit_exact": True}
    return clean


def site_state(run: dict, slot: int, layer: int | None) -> torch.Tensor:
    """(rows, D) the site's state in a recorded ``think_rollout``: the thought z
    fed at ``slot`` (layer None), or that layer at the step consuming it."""
    return (run["thoughts"][:, slot] if layer is None else run["recorded"][:, slot, layer]).float().cpu()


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


def summarize(frame: pd.DataFrame, specs: list[dict], plan: dict, primary: list[str], conditions: tuple[str, ...],
              seed: int) -> dict:
    """Per (checkpoint, spec): every condition's category rates; the probe
    swap's exact-counterfactual rate against each control (exact McNemar,
    donor-clustered bootstrap CI); Holm over the pre-registered primary
    family; and the pre-registered power rule."""
    summary = {"specs": {}, "primary": []}
    rng = np.random.default_rng(seed)
    tested = set()
    for (label, sid), g in frame.groupby(["checkpoint", "spec"], sort=True):
        spec = next(s for s in specs if s["id"] == sid)
        target = f"is_cf_{spec['variable']}"
        by = {c: g[g.condition == c].sort_values("row").reset_index(drop=True) for c in conditions}
        cats = [c for c in g.columns if c.startswith("is_")]
        entry = {"rates": {c: {k: float(by[c][k].mean()) for k in cats if by[c][k].notna().all()}
                           for c in conditions}, "n": len(by["probe"]),
                 "same_value_n": len(by["same_value"]), "contrasts": {}}
        for ctl in CONTROLS:
            if not (by["probe"].row.to_numpy() == by[ctl].row.to_numpy()).all():
                raise SystemExit(f"{label} {sid}: unpaired outcomes")
            a, b = by["probe"][target].to_numpy(), by[ctl][target].to_numpy()
            test = ST.mcnemar(a, b)
            test["ci95_donor_clustered"] = ST.cluster_bootstrap_difference(a, b, by["probe"].donor_index.to_numpy(),
                                                                           rng)
            entry["contrasts"][ctl] = test
            if spec.get("primary") and label in primary:
                summary["primary"].append({"checkpoint": label, "spec": sid, "control": ctl, "p": test["p"]})
                tested.add((label, sid))
        entry["same_value_unchanged"] = float(by["same_value"]["is_unchanged"].mean()) if len(by["same_value"]) \
            else None
        entry["none_unchanged"] = float(by["none"]["is_unchanged"].mean())
        summary["specs"][f"{label}/{sid}"] = entry
    # A pre-registered primary contrast with no recipients stays in the family, untested (p = 1).
    for label in primary:
        for spec in specs:
            if spec.get("primary") and (label, spec["id"]) not in tested:
                summary["specs"][f"{label}/{spec['id']}"] = {
                    "n": 0, "untested": True, "power": power_label(0, spec["plausible_effect"], plan["mde"])}
                summary["primary"] += [{"checkpoint": label, "spec": spec["id"], "control": ctl, "p": 1.0,
                                        "untested": True} for ctl in CONTROLS]
    if len(summary["primary"]) != plan["holm_family"]:
        raise SystemExit("the primary family is not the pre-registered size")
    adjusted, reject = ST.holm([c["p"] for c in summary["primary"]], plan["familywise_alpha"])
    for c, p, r in zip(summary["primary"], adjusted, reject):
        c["p_holm"], c["reject"] = p, r
    for key, entry in summary["specs"].items():
        label, sid = key.split("/", 1)
        spec = next(s for s in specs if s["id"] == sid)
        if not (spec.get("primary") and label in primary):
            entry["beats_both_controls_under_holm"] = None  # not in the confirmatory family
            continue
        if entry.get("untested"):
            entry["beats_both_controls_under_holm"] = False
            continue
        entry["power"] = power_label(entry["n"], spec["plausible_effect"], plan["mde"])
        # The same MDE at the observed control rates (p0 is a convention; binary variables may sit higher).
        entry["power"]["mde_at_observed_control"] = {
            ctl: ST.mde(entry["n"], entry["rates"][ctl].get(f"is_cf_{spec['variable']}", float("nan")),
                        plan["mde"]["alpha"], plan["mde"]["power"]) for ctl in CONTROLS}
        entry["beats_both_controls_under_holm"] = all(
            any(c["spec"] == sid and c["checkpoint"] == label and c["control"] == ctl and c["reject"]
                and entry["contrasts"][ctl]["difference"] > 0 for c in summary["primary"]) for ctl in CONTROLS)
    return summary


def job_parser(doc: str) -> argparse.ArgumentParser:
    """The causal jobs' shared arguments."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path, or label=parent")
    ap.add_argument("--primary", nargs="+", required=True, help="labels whose primary specs form the Holm family")
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def job_checkpoints(ap: argparse.ArgumentParser, args) -> list[tuple[str, str]]:
    checkpoints = [tuple(c.split("=", 1)) for c in args.checkpoint]
    if any(len(c) != 2 for c in checkpoints) or len({c[0] for c in checkpoints}) != len(checkpoints):
        ap.error("--checkpoint takes distinct label=path pairs")
    if not set(args.primary) <= {c[0] for c in checkpoints}:
        ap.error("--primary names checkpoints")
    return checkpoints


def check_plan_inputs(plan: dict, capture: Path, checkpoints: list[tuple[str, str]]) -> dict:
    """The capture manifest, after checking the plan was built from this
    capture's site checkpoint and every label is in the capture."""
    capture_manifest = json.loads((capture / "manifest.json").read_text())
    for label, _ in checkpoints:
        if label not in capture_manifest["checkpoints"]:
            raise SystemExit(f"{label}: not in the capture (its subspaces and probes come from there)")
    site_digest = capture_manifest["checkpoints"][plan["site_checkpoint"]]["sha256"]
    if plan["inputs"]["necessity"]["checkpoint_sha256"] != site_digest or \
            plan["inputs"]["capture_manifest_sha256"] != sha256_file(capture / "manifest.json"):
        raise SystemExit("the plan's necessity rates or probe sites are not from this capture's site checkpoint")
    return capture_manifest


def start_job(args, schema: str, modules: list[str], capture_manifest: dict, prompts: pd.DataFrame) -> dict:
    """The job's device, pretrained model, environment, recipient pool and
    manifest, with the output directory, source copy and spec copy written."""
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
    env = TextEnv(corpus, pre.env.max_answer, think=args.think_slots)
    pool, problems = recipient_pool(corpus, env.slots, prompts, modules)
    pmods = np.asarray(pool.modules)
    manifest = {"schema": schema, "argv": sys.argv, "pretrain": {"path": str(args.pretrain), "sha256": pre.digest},
                "capture": {"path": str(args.capture), "manifest_sha256": sha256_file(args.capture / "manifest.json")},
                "spec_sha256": sha256_file(args.spec), "corpus": corpus.contract(), "seed": args.seed,
                "pool": {m: int((pmods == m).sum()) for m in modules}, "checkpoints": {}}
    return {"device": device, "pre": pre, "env": env, "pool": pool, "problems": problems, "pmods": pmods,
            "modules": modules, "manifest": manifest}


def checkpoint_runs(job: dict, checkpoints: list[tuple[str, str]], capture_manifest: dict, args):
    """Per checkpoint, a dict of its label, actor, decoder, the checked clean
    pool run (``clean``), its correct mask and its manifest report, each
    policy verified as the capture's and its hook-free rollout as
    ``env.rollout``'s (fail closed). The dict is cleared before the next
    checkpoint loads, so a caller that passes it to a function (``fn(**ck)``)
    holds no model or clean run across checkpoints."""
    pre, env, pool, pmods = job["pre"], job["env"], job["pool"], job["pmods"]
    for label, path in checkpoints:
        if path != "parent":
            load_parent(Path(path))
        actor, std, decoder, ck_slots, _decode_sample, iteration, digest = policy_at(pre, label, path, args,
                                                                                     job["device"])
        if ck_slots != env.slots:
            raise SystemExit(f"{label}: {ck_slots} thinking slots, not {env.slots}")
        if digest != capture_manifest["checkpoints"][label]["sha256"]:
            raise SystemExit(f"{label}: not the checkpoint the capture recorded")
        clean = checked_clean_run(actor, decoder, env, pool, env.slots)
        correct = np.array([a == g for a, g in zip(clean["answers"], pool.answers)])
        report = {"path": path, "sha256": digest, "iteration": iteration, "parity": clean["parity"],
                  "clean_correct": {m: int(correct[pmods == m].sum()) for m in job["modules"]}, "specs": {}}
        ck = {"label": label, "actor": actor, "decoder": decoder, "clean": clean, "correct": correct,
              "report": report}
        del actor, std, decoder, clean
        yield ck
        job["manifest"]["checkpoints"][label] = report
        ck.clear()
        torch.cuda.empty_cache()


def finish_job(args, manifest: dict) -> None:
    manifest["sha256"] = {str(p.relative_to(args.out_dir)): sha256_file(p)
                          for p in sorted(args.out_dir.rglob("*")) if p.is_file()}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main(argv=None):
    ap = job_parser(__doc__)
    args = ap.parse_args(argv)
    checkpoints = job_checkpoints(ap, args)
    plan = json.loads(args.spec.read_text())
    specs = validate_spec(plan, args.think_slots, args.primary)
    capture_manifest = check_plan_inputs(plan, args.capture, checkpoints)
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    for spec in specs:  # the target exists for the module (before any GPU work)
        first = prompts.question[prompts.module == spec["module"]].iloc[0]
        if spec["target"] not in MP.targets(MV.parse(spec["module"], first)):
            raise SystemExit(f"{spec['id']}: {spec['target']} is not a probe target of {spec['module']}")

    job = start_job(args, SCHEMA, sorted({s["module"] for s in specs}), capture_manifest, prompts)
    device, env, pool, problems, pmods = job["device"], job["env"], job["pool"], job["problems"], job["pmods"]
    slots, columns = env.slots, capture_manifest["columns"]
    records, subspaces = [], {}
    def run_checkpoint(label, actor, decoder, clean, correct, report):
        for spec in specs:
            sid = spec["id"]
            gen = torch.Generator().manual_seed(spec_seed(args.seed, label, sid, "deltas"))
            rng = np.random.default_rng(spec_seed(args.seed, label, sid, "pairs"))
            cand = np.flatnonzero((pmods == spec["module"]) & correct)
            cp = [problems[i] for i in cand]
            donor = CF.pair(cp, cp, spec["variable"], rng)
            same = CF.pair(cp, cp, spec["variable"], rng, rule=CF.same_value)
            # The primary contrasts need only a donor; same_value is scored where a same-value donor exists.
            keep = donor >= 0
            rec, don, sam = cand[keep], cand[donor[keep]], cand[np.maximum(same[keep], 0)]
            has_same = same[keep] >= 0
            report["specs"][sid] = {"recipients": len(rec), "candidates": len(cand),
                                    "no_donor": int((donor < 0).sum()), "same_value_recipients": int(has_same.sum())}
            if len(rec) == 0:
                print(f"{label} {sid}: no recipients", flush=True)
                continue
            sub = fit_subspace(args.capture, label, prompts, spec, columns)
            subspaces[f"{label}/{sid}"] = sub["U"].numpy()
            u = sub["U"]
            part = pool.select(rec)
            layer = LAYER_NAMES.index(spec["layer"]) if spec["layer"] != "z" else None
            # The recipients' own batch, unpatched: its answers must be the pool run's (fail closed), and the
            # recipients' site states come from it; the donors' come from the pool run.
            own = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer, record=True)
            moved = sum(a != clean["answers"][i] for a, i in zip(own["answers"], rec))
            if moved:
                raise SystemExit(f"{label} {sid}: {moved} recipients answer differently in their own batch")
            x, x_pool = site_state(own, spec["slot"], layer), site_state(clean, spec["slot"], layer)
            d = deltas(x, x_pool[don], x_pool[sam], u, gen)
            d["same_value"][~torch.as_tensor(has_same)] = 0
            preds = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, don)]
            preds_same = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, sam)]
            report["specs"][sid].update({
                **{k: v for k, v in sub.items() if k not in ("U", "singular_values")},
                "singular_values": sub["singular_values"].tolist(),
                "delta_norms": {c: float(v.norm(dim=1).mean()) for c, v in d.items()},
                "site_norm": float(x.norm(dim=1).mean())})
            for cond in CONDITIONS:
                delta = d[cond].to(device)
                if layer is None:
                    forced = own["thoughts"].clone()
                    forced[:, spec["slot"]] += delta
                    override = torch.arange(slots, device=device) == spec["slot"]
                    out = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                        think_forced=forced, think_override=override)
                else:
                    out = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                        patches=[(layer, spec["slot"], lambda v, delta=delta: v + delta)])
                cats = preds_same if cond == "same_value" else preds
                for i, (a, pr) in enumerate(zip(out["answers"], cats)):
                    if cond == "same_value" and not has_same[i]:
                        continue
                    records.append({"checkpoint": label, "spec": sid, "condition": cond, "row": i,
                                    "recipient": pool.questions[rec[i]],
                                    "donor": pool.questions[(sam if cond == "same_value" else don)[i]],
                                    "donor_index": int((sam if cond == "same_value" else don)[i]),
                                    "answer": a, **{f"is_{k}": v for k, v in
                                                    CF.classify(a, pr, lambda p, q: p == q).items()},
                                    **{f"pred_{k}": v for k, v in pr.items()}})
            print(f"{label} {sid}: {len(rec)} recipients ({len(cand)} correct)", flush=True)

    for ck in checkpoint_runs(job, checkpoints, capture_manifest, args):
        run_checkpoint(**ck)
    frame = pd.DataFrame(records)
    frame.to_parquet(args.out_dir / "outcomes.parquet")
    np.savez(args.out_dir / "subspaces.npz", **subspaces)
    summary = summarize(frame, specs, plan, args.primary, CONDITIONS, args.seed)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    finish_job(args, job["manifest"])


if __name__ == "__main__":
    main()
