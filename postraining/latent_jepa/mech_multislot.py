"""C1 multi-slot: the subspace interchange at every slot where the variable is
decodable, for the thought-mechanism study
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.3 C1, §5.3a).

C1 job 1 swapped one pre-registered site and found nothing, but a code carried
redundantly over several slots, or re-derived by later slots from the
question, survives a one-slot swap. This job swaps every decodable slot at
once (``mech_c1_spec --kind multislot``: per slot, its most selective cell),
with each later state recomputed from the patched ones.

Recipients, donors, same-value donors and outcome categories are C1's
(``mech_causal``). Each condition is an online patch at every site (slot s,
layer l): fn(v) of the state v *as this run computed it*, so a later site
sees the earlier sites' effect (consistent recomputation):
- ``none``: no patch, the recipients' own batch;
- ``probe``: v + U Uᵀ (x_d − v), U the slot's own probe subspace;
- ``random``: v + R Rᵀ (x_d − v), R a random orthonormal r-frame per recipient
  and slot;
- ``matched``: v plus a random unit direction scaled to ‖U Uᵀ (x_d − v)‖;
- ``complement``: v + (I − U Uᵀ)(x_d − v);
- ``whole``: x_d, the donor's state at every site (within-module donor);
- ``whole_z``: the donor's thoughts z_s at every site's slot, each later
  slot's thought drawn from the recomputed state;
- ``whole_all_z``: the donor's thoughts at *all* slots, everything after
  recomputed (C3's ``full_all`` with this job's donors);
- ``same_value``: U Uᵀ from a same-value donor (must leave the answer).
x_d is the donor's own clean state at the site (the pool run).

Primary contrasts, Holm and the power rule are ``mech_causal.summarize``'s:
the exact-counterfactual rate under ``probe`` against ``random`` and
``matched``. ``whole`` and ``whole_z`` bound what any subspace at these sites
can do, and no more: a site at block4 or h writes no K/V at its own slot
(only the recurrence carries it), the lower layers' K/V at a residual site
stay the recipient's own, and undecodable slots are not patched. So a null
``whole`` does not show that the readout re-derives the answer from the
question. ``whole_all_z`` is that bound: every thought is the donor's, so
the answer can depend on the recipient's thoughts only through the question
the recomputed slots attend to. It, not ``whole``, decides "re-derived from
the question".

Outputs (``--out-dir`` must not exist): ``outcomes.parquet``,
``summary.json``, ``subspaces.npz``, the spec and source copies, and
``manifest.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from . import mech_counterfactual as CF
from . import mech_probes as MP
from . import mech_variables as MV
from .mech_capture import LAYER_NAMES, RECURRENCE_ONLY
from .mech_causal import (
    CONTROLS,
    check_plan_inputs,
    checkpoint_runs,
    finish_job,
    fit_subspace,
    job_checkpoints,
    job_parser,
    random_frames,
    spec_seed,
    start_job,
    summarize,
)
from .mech_rollout import THOUGHT, think_rollout

SCHEMA = "latent_jepa_mech_multislot/v1"
SPEC_SCHEMA = "latent_jepa_mech_multislot_spec/v1"
CONDITIONS = ("none", "probe", "random", "matched", "complement", "whole", "whole_z", "whole_all_z", "same_value")


def validate_spec(plan: dict, slots: int, primary_labels: list[str]) -> list[dict]:
    if plan.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"the plan is not a {SPEC_SCHEMA} spec")
    specs = plan["specs"]
    if len({s["id"] for s in specs}) != len(specs):
        raise SystemExit("spec ids are unique")
    for s in specs:
        if s["module"] not in CF.INTERCHANGES or s["variable"] not in CF.INTERCHANGES[s["module"]]:
            raise SystemExit(f"{s['id']}: no interchange for {s['module']} {s['variable']}")
        if not s["sites"] or len({x["slot"] for x in s["sites"]}) != len(s["sites"]):
            raise SystemExit(f"{s['id']}: one site per slot, at least one")
        for x in s["sites"]:
            if not 0 <= x["slot"] < slots or x["layer"] not in ("z", *LAYER_NAMES):
                raise SystemExit(f"{s['id']}: a site is a slot and z or a captured layer")
            if x["slot"] == slots - 1 and x["layer"] in RECURRENCE_ONLY:
                raise SystemExit(f"{s['id']}: {x['layer']} at the last slot reaches nothing")
            if x["rank"] < 1 or x["l2"] <= 0:
                raise SystemExit(f"{s['id']}: rank >= 1, l2 > 0")
        if s.get("primary") and not 0 <= s.get("plausible_effect", -1) <= 1:
            raise SystemExit(f"{s['id']}: a primary spec pre-registers its plausible effect in [0, 1]")
    m = plan.get("mde", {})
    if not (0 <= m.get("p0", -1) < 1 and 0 < m.get("alpha", 0) < 1 and 0 < m.get("power", 0) < 1):
        raise SystemExit("the plan pre-registers the MDE convention (p0, alpha, power)")
    if sorted(plan["primary_labels"]) != sorted(primary_labels) or plan["site_checkpoint"] not in primary_labels:
        raise SystemExit("the plan's primary checkpoints (and its site checkpoint among them) are not --primary")
    family = sum(bool(s.get("primary")) for s in specs) * len(CONTROLS) * len(primary_labels)
    if family != plan["holm_family"] or not np.isclose(plan["familywise_alpha"] / max(family, 1), m["alpha"]):
        raise SystemExit(f"the specs make a Holm family of {family} at the MDE level alpha / family")
    return specs


def layer_index(layer: str) -> int:
    return THOUGHT if layer == "z" else LAYER_NAMES.index(layer)


def site_states(run: dict, sites: list[dict]) -> list[torch.Tensor]:
    """Each site's (rows, D) state in a recorded clean run."""
    return [run["thoughts"][:, x["slot"]] if x["layer"] == "z" else run["recorded"][:, x["slot"], layer_index(x["layer"])]
            for x in sites]


def condition_patches(cond: str, sites: list[dict], us: list[torch.Tensor], donor: list[torch.Tensor],
                      same: list[torch.Tensor], donor_thoughts: torch.Tensor, gen: torch.Generator) -> list:
    """The online (layer, slot, fn) patches of one condition over every site
    (``whole_all_z``: over every slot of ``donor_thoughts``)."""
    if cond == "none":
        return []
    if cond == "whole_all_z":
        return [(THOUGHT, s, lambda z, zd=donor_thoughts[:, s]: zd) for s in range(donor_thoughts.shape[1])]
    if cond == "whole_z":
        return [(THOUGHT, x["slot"], lambda z, zd=donor_thoughts[:, x["slot"]]: zd) for x in sites]
    out = []
    for x, u, xd, xs in zip(sites, us, donor, same):
        n, d = xd.shape
        if cond == "probe":
            fn = (lambda v, u=u, xd=xd: v + (xd - v) @ u @ u.T)
        elif cond == "same_value":
            fn = (lambda v, u=u, xs=xs: v + (xs - v) @ u @ u.T)
        elif cond == "complement":
            fn = (lambda v, u=u, xd=xd: v + (xd - v) - (xd - v) @ u @ u.T)
        elif cond == "whole":
            fn = (lambda v, xd=xd: xd)
        elif cond == "random":
            frames = random_frames(n, d, u.shape[1], gen).to(xd.device)
            fn = (lambda v, r=frames, xd=xd: v + torch.einsum("nd,ndr,ner->ne", xd - v, r, r))
        elif cond == "matched":
            dirs = torch.randn(n, d, generator=gen).to(xd.device)
            dirs = dirs / dirs.norm(dim=1, keepdim=True)
            fn = (lambda v, u=u, xd=xd, w=dirs: v + w * ((xd - v) @ u @ u.T).norm(dim=1, keepdim=True))
        else:
            raise ValueError(cond)
        out.append((layer_index(x["layer"]), x["slot"], fn))
    return out


def main(argv=None):
    ap = job_parser(__doc__)
    args = ap.parse_args(argv)
    checkpoints = job_checkpoints(ap, args)
    plan = json.loads(args.spec.read_text())
    specs = validate_spec(plan, args.think_slots, args.primary)
    capture_manifest = check_plan_inputs(plan, args.capture, checkpoints)
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    for spec in specs:
        first = prompts.question[prompts.module == spec["module"]].iloc[0]
        if spec["target"] not in MP.targets(MV.parse(spec["module"], first)):
            raise SystemExit(f"{spec['id']}: {spec['target']} is not a probe target of {spec['module']}")

    job = start_job(args, SCHEMA, sorted({s["module"] for s in specs}), capture_manifest, prompts)
    device, env, pool, problems, pmods = job["device"], job["env"], job["pool"], job["problems"], job["pmods"]
    slots, columns = env.slots, capture_manifest["columns"]
    records, subspaces = [], {}
    def run_checkpoint(label, actor, decoder, clean, correct, report):
        for spec in specs:
            sid, sites = spec["id"], spec["sites"]
            gen = torch.Generator().manual_seed(spec_seed(args.seed, label, sid, "multislot"))
            rng = np.random.default_rng(spec_seed(args.seed, label, sid, "pairs"))
            cand = np.flatnonzero((pmods == spec["module"]) & correct)
            cp = [problems[i] for i in cand]
            donor = CF.pair(cp, cp, spec["variable"], rng)
            same = CF.pair(cp, cp, spec["variable"], rng, rule=CF.same_value)
            keep = donor >= 0
            rec, don = cand[keep], cand[donor[keep]]
            has_same = same[keep] >= 0
            sam = np.where(has_same, cand[np.maximum(same[keep], 0)], rec)  # no same-value donor: itself (unscored)
            report["specs"][sid] = {"recipients": len(rec), "candidates": len(cand),
                                    "no_donor": int((donor < 0).sum()), "same_value_recipients": int(has_same.sum()),
                                    "sites": []}
            if len(rec) == 0:
                print(f"{label} {sid}: no recipients", flush=True)
                continue
            us = []
            for x in sites:
                sub = fit_subspace(args.capture, label, prompts, {**spec, **x}, columns)
                us.append(sub["U"].to(device))
                subspaces[f"{label}/{sid}/slot{x['slot']}"] = sub["U"].numpy()
                report["specs"][sid]["sites"].append(
                    {**x, **{k: v for k, v in sub.items() if k not in ("U", "singular_values")},
                     "singular_values": sub["singular_values"].tolist()})
            part = pool.select(rec)
            own = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer, record=True)
            moved = sum(a != clean["answers"][i] for a, i in zip(own["answers"], rec))
            if moved:
                raise SystemExit(f"{label} {sid}: {moved} recipients answer differently in their own batch")
            states = site_states(clean, sites)
            xd = [st[torch.as_tensor(don, device=st.device)].float() for st in states]
            xs = [st[torch.as_tensor(sam, device=st.device)].float() for st in states]
            zd = clean["thoughts"][torch.as_tensor(don, device=device)].float()
            preds = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, don)]
            preds_same = [CF.predictions(problems[r], problems[j]) for r, j in zip(rec, sam)]
            for cond in CONDITIONS:
                out = think_rollout(actor, decoder, part, slots=slots, max_answer=env.max_answer,
                                    patches=condition_patches(cond, sites, us, xd, xs, zd, gen))
                if cond == "none" and out["answers"] != own["answers"]:
                    raise SystemExit(f"{label} {sid}: the unpatched run is not the recipients' own")
                cats = preds_same if cond == "same_value" else preds
                donors = sam if cond == "same_value" else don
                for i, (a, pr) in enumerate(zip(out["answers"], cats)):
                    if cond == "same_value" and not has_same[i]:
                        continue
                    records.append({"checkpoint": label, "spec": sid, "condition": cond, "row": i,
                                    "recipient": pool.questions[rec[i]], "donor": pool.questions[donors[i]],
                                    "donor_index": int(donors[i]), "answer": a,
                                    **{f"is_{k}": v for k, v in CF.classify(a, pr, lambda p, q: p == q).items()},
                                    **{f"pred_{k}": v for k, v in pr.items()}})
            print(f"{label} {sid}: {len(rec)} recipients at slots {[x['slot'] for x in sites]}", flush=True)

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
