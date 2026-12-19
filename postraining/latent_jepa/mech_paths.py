"""C3, the causal paths by which thoughts reach the answer, for the
thought-mechanism study (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md
§5.3 C3, §5.3a).

Thoughts reach the answer only through attention keys and values: slot j's
K/V read by the readout (``</think>``, ``<answer>``, the answer steps; path
i), read by later slots (path ii), and the recurrence z_{j+1} = mu(state
after z_j) (path iii), which itself acts on the answer only through later
slots' K/V. The closers are forced tokens, so after the last slot nothing
but K/V carries the thoughts forward. Hence two structural identities, which
the job does not run as separate conditions:
- recurrence-only at *every* slot leaves the readout the clean K/V at every
  slot (null by construction), so recurrence-only runs one slot at a time;
  recurrence and slot-K/V at the last slot reach nothing at all;
- K/V-only at every slot writes, at each slot, the K/V of the donor's thought
  in the context of the donor K/V before it: the readout's cache is the full
  swap's exactly, so it equals ``full_all`` (asserted by the CUDA test).

Recipients are the dev prompts after the capture's (``mech_causal``'s pool)
that the checkpoint answers correctly; each gets a random within-module donor
among them with a different answer. Donor thoughts are the donor's own clean
thoughts. Conditions (``mech_rollout.PathPlan``):

- primary, at every slot: ``full_all`` (the donor's thoughts fed at every
  slot, later slots' K/V and the readout recomputed from them),
  ``kv_readout_all`` (donor K/V visible only to the readout; the slot chain
  is the clean one), ``kv_slots_all`` (donor K/V visible only to later
  slots; the readout sees the clean copies of the chain that results),
  ``knockout_readout_all`` (the readout sees no slot key: the question-only
  readout) and ``latest_only``;
- per slot j (descriptive): ``full``, ``kv_all``, ``recurrence``,
  ``kv_readout`` and ``kv_slots`` at j alone (``kv_all_s{j}`` against
  ``full_s{j}`` isolates the recurrence's share at j).

The K/V conditions are approximations and do not decompose ``full_all``:
- ``kv_readout_all``'s donor copy at slot j is the donor thought's K/V
  computed while attending to the recipient's *clean* earlier slots, not the
  donor chain's; only the input-dependent part of layer 1 is the donor's own.
- ``kv_slots_all``'s clean readout copies at layers >= 2 are computed by
  queries that attended to the donor's earlier slot copies, so they carry
  donor content; only their first layer is clean.

Each dual-step condition is scored against its own null, the same plan with
donor = the thoughts of the recipients' own unplanned batch (``none``). That
null differs from the plain run only by the attention kernel's reduction
order over the extra masked key copy (bounded at 1e-3 in the thought means by
the CUDA test). ``full``, the knockout and latest-only have no copies, and
their null is the plain run. The statistic is the paired change rate (answer
differs from the clean answer) under the condition against its null: exact
McNemar, a donor-clustered bootstrap CI, Holm over the pre-registered primary
family (primary modules x primary conditions on the primary checkpoints),
and ``mech_causal``'s power rule.

Outputs (``--out-dir`` must not exist): ``outcomes.parquet`` (one row per
recipient and condition: the answer, changed, the donor's answer, correct),
``summary.json``, the spec and source copies, and ``manifest.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from . import mech_stats as ST
from .mech_causal import (
    check_plan_inputs,
    checkpoint_runs,
    finish_job,
    job_checkpoints,
    job_parser,
    power_label,
    spec_seed,
    start_job,
)
from .mech_rollout import DUAL_MODES, PathPlan, think_rollout

SCHEMA = "latent_jepa_mech_paths/v1"
SPEC_SCHEMA = "latent_jepa_mech_paths_spec/v1"
PRIMARY_MODULES = ("numbers__place_value", "comparison__sort", "arithmetic__div", "arithmetic__add_or_sub",
                   "numbers__round_number")
SECONDARY_MODULES = ("comparison__kth_biggest", "comparison__closest", "comparison__pair", "numbers__gcd")
PRIMARY_CONDITIONS = ("full_all", "kv_readout_all", "kv_slots_all", "knockout_readout_all", "latest_only")
REMOVAL_CONDITIONS = ("knockout_readout_all", "latest_only")  # no donor: their ceiling is necessity's no_think
SLOT_MODES = ("full", "kv_all", "recurrence", "kv_readout", "kv_slots")


LAST_SLOT_NULLS = ("recurrence", "kv_slots")  # at the last slot there is no later slot to reach


def conditions(slots: int) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (PathPlan mode, its slots); the primary all-slot conditions
    first, then the per-slot ones without the last slot's structural nulls."""
    every = tuple(range(slots))
    out = {"full_all": ("full", every), "kv_readout_all": ("kv_readout", every),
           "kv_slots_all": ("kv_slots", every), "knockout_readout_all": ("knockout_readout", every),
           "latest_only": ("latest_only", ())}
    out.update({f"{mode}_s{j}": (mode, (j,)) for j in range(slots) for mode in SLOT_MODES
                if not (j == slots - 1 and mode in LAST_SLOT_NULLS)})
    return out


def null_of(name: str, mode: str) -> str:
    """The condition a condition is scored against."""
    return f"{name}_null" if mode in DUAL_MODES else "none"


def pair_within(answers: list[str], rng: np.random.Generator) -> np.ndarray:
    """Per recipient, the first other recipient with a different answer in a
    random order (-1 if none)."""
    n = len(answers)
    out = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        for j in rng.permutation(n):
            if j != i and answers[j] != answers[i]:
                out[i] = j
                break
    return out


def validate_spec(plan: dict, primary_labels: list[str]) -> list[dict]:
    if plan.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"the plan is not a {SPEC_SCHEMA} spec")
    specs = plan["specs"]
    cells = sorted((s["module"], s["condition"]) for s in specs if s.get("primary"))
    if cells != sorted((m, c) for m in PRIMARY_MODULES for c in PRIMARY_CONDITIONS):
        raise SystemExit("the primary specs are every primary module and condition, once")
    if any(not 0 <= s.get("plausible_effect", -1) <= 1 for s in specs):
        raise SystemExit("every spec pre-registers its plausible effect in [0, 1]")
    m = plan.get("mde", {})
    if not (0 <= m.get("p0", -1) < 1 and 0 < m.get("alpha", 0) < 1 and 0 < m.get("power", 0) < 1):
        raise SystemExit("the plan pre-registers the MDE convention (p0, alpha, power)")
    if sorted(plan["primary_labels"]) != sorted(primary_labels) or plan["site_checkpoint"] not in primary_labels:
        raise SystemExit("the plan's primary checkpoints are not --primary")
    family = len(cells) * len(primary_labels)
    if family != plan["holm_family"] or not np.isclose(plan["familywise_alpha"] / family, m["alpha"]):
        raise SystemExit(f"the specs make a Holm family of {family} at the MDE level alpha / family")
    if set(plan["secondary_modules"]) != set(SECONDARY_MODULES):
        raise SystemExit("the secondary modules are the pre-registered ones")
    return specs


def summarize(frame: pd.DataFrame, plan: dict, primary: list[str], slots: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    effect = {(s["module"], s["condition"]): s for s in plan["specs"]}
    out, family = {}, []
    for (label, module), g in frame.groupby(["checkpoint", "module"], sort=True):
        by = {c: h.sort_values("row").reset_index(drop=True) for c, h in g.groupby("condition")}
        entry = {"n": len(by["none"]), "rates": {}, "contrasts": {}}
        for c, h in by.items():
            entry["rates"][c] = {k: float(h[k].mean()) for k in ("changed", "is_donor", "correct")}
        for name, (mode, _) in conditions(slots).items():
            ref = null_of(name, mode)
            a, b = by[name], by[ref]
            if not (a.row.to_numpy() == b.row.to_numpy()).all():
                raise SystemExit(f"{label} {module} {name}: unpaired outcomes")
            test = ST.mcnemar(a.changed.to_numpy(), b.changed.to_numpy())
            test["null"] = ref
            test["ci95_donor_clustered"] = ST.cluster_bootstrap_difference(
                a.changed.to_numpy(), b.changed.to_numpy(), a.donor_index.to_numpy(), rng)
            spec = effect.get((module, name))
            if spec and spec.get("primary") and label in primary:
                test["power"] = power_label(entry["n"], spec["plausible_effect"], plan["mde"])
                family.append({"checkpoint": label, "module": module, "condition": name, "p": test["p"],
                               "difference": test["difference"]})
            entry["contrasts"][name] = test
        out[f"{label}/{module}"] = entry
    tested = {(c["checkpoint"], c["module"], c["condition"]) for c in family}
    for label in primary:  # a primary cell with no recipients stays in the family, untested
        for s in plan["specs"]:
            if s.get("primary") and (label, s["module"], s["condition"]) not in tested:
                family.append({"checkpoint": label, "module": s["module"], "condition": s["condition"], "p": 1.0,
                               "difference": 0.0, "untested": True})
    if len(family) != plan["holm_family"]:
        raise SystemExit("the primary family is not the pre-registered size")
    adjusted, reject = ST.holm([c["p"] for c in family], plan["familywise_alpha"])
    for c, p, r in zip(family, adjusted, reject):
        c["p_holm"], c["reject"] = p, r
        c["moves_answers_under_holm"] = bool(r and c["difference"] > 0)
    return {"modules": out, "primary": family}


def main(argv=None):
    ap = job_parser(__doc__)
    args = ap.parse_args(argv)
    checkpoints = job_checkpoints(ap, args)
    plan = json.loads(args.spec.read_text())
    validate_spec(plan, args.primary)
    capture_manifest = check_plan_inputs(plan, args.capture, checkpoints)
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    modules = sorted({*PRIMARY_MODULES, *SECONDARY_MODULES})
    job = start_job(args, SCHEMA, modules, capture_manifest, prompts)
    device, env, pool, pmods = job["device"], job["env"], job["pool"], job["pmods"]
    slots = env.slots
    records = []

    def run_checkpoint(label, actor, decoder, clean, correct, report):
        for module in modules:
            rng = np.random.default_rng(spec_seed(args.seed, label, module, "paths"))
            cand = np.flatnonzero((pmods == module) & correct)
            donor = pair_within([pool.answers[i] for i in cand], rng)
            keep = donor >= 0
            rec, don = cand[keep], cand[donor[keep]]
            report["specs"][module] = {"recipients": len(rec), "candidates": len(cand)}
            if len(rec) == 0:
                print(f"{label} {module}: no recipients", flush=True)
                continue
            part = pool.select(rec)
            donor_thoughts = clean["thoughts"][torch.as_tensor(don, device=device)].float()
            clean_answers = [clean["answers"][i] for i in rec]
            donor_answers = [clean["answers"][i] for i in don]
            own = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer)
            if own["answers"] != clean_answers:
                raise SystemExit(f"{label} {module}: the recipients' own batch moves answers")
            runs = {}
            for name, (mode, at) in conditions(slots).items():
                if mode in DUAL_MODES or mode == "full":
                    runs[name] = PathPlan(mode, at, donor_thoughts)
                    if mode in DUAL_MODES:
                        runs[f"{name}_null"] = PathPlan(mode, at, own["thoughts"].float())
                else:
                    runs[name] = PathPlan(mode, at)
            outs = {"none": own} | {name: think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                                        plan=plan_) for name, plan_ in runs.items()}
            for name, out in outs.items():
                for i, a in enumerate(out["answers"]):
                    records.append({"checkpoint": label, "module": module, "condition": name, "row": i,
                                    "recipient": pool.questions[rec[i]], "donor_index": int(don[i]),
                                    "answer": a, "changed": a != clean_answers[i],
                                    "is_donor": a == donor_answers[i], "correct": a == pool.answers[rec[i]]})
            print(f"{label} {module}: {len(rec)} recipients, {len(outs)} conditions", flush=True)

    for ck in checkpoint_runs(job, checkpoints, capture_manifest, args):
        run_checkpoint(**ck)

    frame = pd.DataFrame(records)
    frame.to_parquet(args.out_dir / "outcomes.parquet")
    summary = summarize(frame, plan, args.primary, slots, args.seed)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    finish_job(args, job["manifest"])


if __name__ == "__main__":
    main()
