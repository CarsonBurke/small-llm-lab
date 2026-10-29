"""``mech_probe_report``: C1's site rule on a synthetic probe table (CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from postraining.latent_jepa import mech_probe_report as R


def row(column, layer, split, acc, ctl, ranks, classes=4):
    return {"checkpoint": "ck", "module": "m", "target": "t", "split": split, "skipped": False, "kind": "computed",
            "classes": classes, "majority_accuracy": 0.3, "surface_accuracy": 0.4, "n_train": 300, "n_test": 100,
            "column": column, "layer": layer, "accuracy": acc, "lo": acc - 0.05, "hi": acc + 0.05, "l2": 0.01,
            "grad_norm": 1e-4, "control_accuracy": ctl, "shuffled_accuracy": 0.25, "selectivity": acc - ctl,
            **{f"rank{r}": v for r, v in zip((1, 2, 4, 8), ranks)}}


def test_site_takes_the_most_selective_slot_cell_on_held_out_templates():
    f = pd.DataFrame([
        row("think", "h", "template", 0.99, 0.3, (0.5, 0.9, 0.99, 0.99)),  # prompt state: not a site
        row("slot3", "block2", "template", 0.80, 0.30, (0.4, 0.79, 0.8, 0.8)),
        row("slot5", "z", "template", 0.85, 0.30, (0.4, 0.6, 0.85, 0.85)),
        row("slot2", "h", "template", 0.90, 0.60, (0.4, 0.9, 0.9, 0.9)),  # accurate but less selective
        row("slot6", "h", "iid", 0.99, 0.30, (0.9, 0.99, 0.99, 0.99)),  # not the site split
    ])
    s = R.report(f, 8)["sites"]["ck"]["m"]["t"]
    # ranks 1 and 2 fall short and 4 exceeds the 4-class probe's centred rank: the full rank 3
    assert (s["slot"], s["layer"], s["rank"]) == (5, "z", 3)
    cells = R.report(f, 8)["cells"]["ck"]["m"]["t"]["template"]
    assert cells["prompt_state"]["column"] == "think" and cells["thought"]["column"] == "slot2"


def test_ties_go_to_the_earlier_slot_and_rank_is_capped_by_classes():
    f = pd.DataFrame([row("slot4", "h", "template", 0.8, 0.5, (0.6, 0.6, np.nan, np.nan), classes=2),
                      row("slot1", "block3", "template", 0.8, 0.5, (0.6, 0.6, np.nan, np.nan), classes=2)])
    s = R.report(f, 8)["sites"]["ck"]["m"]["t"]
    assert (s["slot"], s["layer"], s["rank"]) == (1, "block3", 1)


def test_site_skips_last_slot_cells_that_reach_nothing():
    f = pd.DataFrame([row("slot7", "h", "template", 0.95, 0.3, (0.95,) * 4),
                      row("slot7", "block4", "template", 0.95, 0.3, (0.95,) * 4),
                      row("slot7", "block3", "template", 0.90, 0.3, (0.9,) * 4),
                      row("slot0", "h", "template", 0.5, 0.3, (0.5,) * 4)])
    s = R.report(f, 8)["sites"]["ck"]["m"]["t"]
    assert (s["slot"], s["layer"]) == (7, "block3")


def test_site_falls_back_to_range_then_iid_where_template_did_not_run():
    f = pd.DataFrame([row("slot2", "h", "iid", 0.9, 0.3, (0.9,) * 4), row("slot4", "h", "range", 0.6, 0.3, (0.6,) * 4)])
    s = R.report(f, 8)["sites"]["ck"]["m"]["t"]
    assert (s["split"], s["slot"]) == ("range", 4)
    s = R.report(f[f.split == "iid"], 8)["sites"]["ck"]["m"]["t"]
    assert (s["split"], s["slot"]) == ("iid", 2)


def test_slot_sites_mark_slots_decodable_by_a_margin_over_majority_and_control():
    m = R.DECODABLE_MARGIN
    f = pd.DataFrame([row("slot1", "h", "template", 0.9, 0.3, (0.9,) * 4),
                      row("slot1", "block2", "template", 0.8, 0.5, (0.8,) * 4),
                      row("slot2", "z", "template", 0.36 + m, 0.3, (0.4,) * 4),  # lo .31 + margin: kept
                      row("slot3", "h", "template", 0.34 + m, 0.3, (0.4,) * 4),  # lo .29 + margin: not
                      row("slot4", "h", "template", 0.36, 0.3, (0.36,) * 4),  # above both, within the margin: not
                      row("slot7", "h", "template", 0.99, 0.3, (0.99,) * 4)])  # reaches nothing
    out = R.report(f, 8)["slot_sites"]["ck"]["m"]["t"]
    assert [(s["slot"], s["layer"], s["decodable"]) for s in out] == [
        (1, "h", True), (2, "z", True), (3, "h", False), (4, "h", False)]
