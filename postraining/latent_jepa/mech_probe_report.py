"""The probe report and C1's pre-registered site rule, from ``mech_probes``
output (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.2, §5.3a).
CPU only; reads parquet shards, runs no model.

Per (checkpoint, module, target, split) it reports:
- the prompt-state control: the best cell at ``q_last`` or ``<think>`` (no
  thought seen yet);
- the best thought cell: a slot column at any layer, or z_s;
- the answer-side cell: ``</think>``, ``<answer>`` or an answer column;
- each with its accuracy, bootstrap CI, control-task and shuffled-label
  accuracy, selectivity, rank-r curve, and train N.

``site`` is C1's rule, fixed before any C1 result: among slot cells (slot
columns at every layer, and z_s; not block4 or h at the last slot, which
reach nothing), the highest selectivity on the held-out ``template`` split
(else ``range``, else ``iid``, where the stricter split could not be run),
ties broken by the earlier slot, then the earlier layer.
The rank is the smallest r whose rank-r accuracy is within ``RANK_TOLERANCE``
of the full probe on that split, else the full probe's centred rank
min(classes - 1, 8); the L2 is the one that probe chose.

``slot_sites`` is the multi-slot rule (C1 multi-slot): on the same split, per
slot, the slot's most selective live cell with the same rank rule, marked
``decodable`` when its accuracy's CI lower bound exceeds both the majority
baseline and that cell's control-task accuracy by ``DECODABLE_MARGIN``. The
cell is selected on the same test rows its CI is computed from, so the bound
is optimistic (the winner's curse over the slot's layers); the margin, fixed
before any multi-slot outcome, absorbs that selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mech_capture import LAYER_NAMES, RECURRENCE_ONLY
from .mech_probes import RANKS

# The site split: the most stringent held-out split the probe ran on (a
# template split is skipped where the module has one held-out template too
# few, or the held-out templates carry classes the train rows lack).
SITE_SPLITS = ("template", "range", "iid")
RANK_TOLERANCE = 0.02
# The multi-slot rule's margin over the baselines. A slot's cell is the best of
# its layers on the same test rows its CI comes from, so its lower bound is
# optimistic (the winner's curse); the margin absorbs that selection.
DECODABLE_MARGIN = 0.05
PROMPT_COLUMNS = ("q_last", "think")
LAYER_ORDER = {name: i for i, name in enumerate(("z", *LAYER_NAMES))}


def load(probes: Path) -> pd.DataFrame:
    shards = sorted(probes.glob("shard*/probes.parquet")) or [probes / "probes.parquet"]
    return pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)


def is_slot(column: str) -> bool:
    return column.startswith("slot")


def cell_view(row: pd.Series) -> dict:
    out = {k: row[k] for k in ("column", "layer", "accuracy", "lo", "hi", "control_accuracy", "shuffled_accuracy",
                                "selectivity", "n_train", "n_test", "l2", "grad_norm")}
    out["ranks"] = {r: row.get(f"rank{r}") for r in RANKS}
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in out.items()}


def best(cells: pd.DataFrame, key: str = "selectivity") -> pd.Series | None:
    if cells.empty:
        return None
    order = cells.assign(_slot=cells.column.map(lambda c: int(c[4:]) if is_slot(c) else -1),
                         _layer=cells.layer.map(LAYER_ORDER))
    order = order.sort_values([key, "_slot", "_layer"], ascending=[False, True, True], kind="stable")
    return order.iloc[0]


def rank_rule(row: pd.Series) -> int:
    """The smallest r within ``RANK_TOLERANCE`` of the full probe, else its centred rank."""
    for r in RANKS:
        if r <= row["classes"] - 1 and np.isfinite(row[f"rank{r}"]) and \
                row[f"rank{r}"] >= row["accuracy"] - RANK_TOLERANCE:
            return r
    return min(int(row["classes"]) - 1, max(RANKS))


def site_view(row: pd.Series, split: str) -> dict:
    return {"split": split, "slot": int(row["column"][4:]), "layer": row["layer"], "rank": rank_rule(row),
            "l2": float(row["l2"]), "selectivity": float(row["selectivity"]), "accuracy": float(row["accuracy"]),
            "lo": float(row["lo"]), "control_accuracy": float(row["control_accuracy"]),
            "majority": float(row["majority_accuracy"]), "n_train": int(row["n_train"])}


def live_slot_cells(cells: pd.DataFrame, slots: int) -> tuple[pd.DataFrame, str | None]:
    """The slot cells that can reach the answer (``RECURRENCE_ONLY`` layers at
    the last slot act on nothing), on the site split."""
    dead = (cells.column == f"slot{slots - 1}") & cells.layer.isin(RECURRENCE_ONLY)
    live = cells[cells.column.map(is_slot) & ~dead]
    split = next((sp for sp in SITE_SPLITS if (live.split == sp).any()), None)
    return (live[live.split == split] if split else live.iloc[:0]), split


def slot_sites(cells: pd.DataFrame, slots: int) -> list[dict]:
    """The multi-slot rule, per slot: the slot's most selective live cell on the
    site split, marked ``decodable`` when its accuracy's CI lower bound exceeds
    both the majority baseline and that cell's control-task accuracy by
    ``DECODABLE_MARGIN``."""
    live, split = live_slot_cells(cells, slots)
    out = []
    for s in range(slots):
        row = best(live[live.column == f"slot{s}"])
        if row is not None:
            view = site_view(row, split)
            view["decodable"] = bool(view["lo"] >= max(view["majority"], view["control_accuracy"]) + DECODABLE_MARGIN)
            out.append(view)
    return out


def site(cells: pd.DataFrame, slots: int) -> dict | None:
    """C1's pre-registered site for one (checkpoint, module, target)."""
    live, split = live_slot_cells(cells, slots)
    row = best(live)
    return None if row is None else site_view(row, split)


def capture_slots(probes: Path) -> int:
    """The thinking slots of the capture the probes read (its manifest's columns)."""
    manifests = sorted(probes.glob("shard*/manifest.json")) or [probes / "manifest.json"]
    captures = {json.loads(m.read_text())["capture"] for m in manifests}
    if len(captures) != 1:
        raise SystemExit(f"the probe shards read {len(captures)} captures")
    columns = json.loads((Path(captures.pop()) / "manifest.json").read_text())["columns"]
    return sum(is_slot(c) for c in columns)


def report(frame: pd.DataFrame, slots: int) -> dict:
    live = frame[~frame.skipped]
    out = {}
    for (ck, module, target, split), g in live.groupby(["checkpoint", "module", "target", "split"], sort=True):
        prompt = best(g[g.column.isin(PROMPT_COLUMNS)], "accuracy")
        thought = best(g[g.column.map(is_slot)], "accuracy")
        answer = best(g[~g.column.isin(PROMPT_COLUMNS) & ~g.column.map(is_slot)], "accuracy")
        first = g.iloc[0]
        out.setdefault(ck, {}).setdefault(module, {}).setdefault(target, {})[split] = {
            "kind": first["kind"], "classes": int(first["classes"]), "majority": float(first["majority_accuracy"]),
            "surface": float(first["surface_accuracy"]), "n_train": int(first["n_train"]),
            "n_test": int(first["n_test"]),
            "max_grad_norm": float(g.grad_norm.max()),
            "prompt_state": None if prompt is None else cell_view(prompt),
            "thought": None if thought is None else cell_view(thought),
            "answer_side": None if answer is None else cell_view(answer),
            # per slot: the best layer's accuracy (the per-slot profile)
            "slot_profile": {c: float(h.accuracy.max()) for c, h in g[g.column.map(is_slot)].groupby("column")},
        }
    sites, multi = {}, {}
    for (ck, module, target), g in live.groupby(["checkpoint", "module", "target"], sort=True):
        if (s := site(g, slots)) is not None:
            sites.setdefault(ck, {}).setdefault(module, {})[target] = s
            multi.setdefault(ck, {}).setdefault(module, {})[target] = slot_sites(g, slots)
    skipped = frame[frame.skipped][["module", "target", "split", "n_train", "n_test", "classes"]].drop_duplicates()
    return {"cells": out, "sites": sites, "slot_sites": multi, "skipped": skipped.to_dict("records")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.write_text(json.dumps(report(load(args.probes), capture_slots(args.probes)), indent=1, default=float))


if __name__ == "__main__":
    main()
