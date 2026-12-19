"""Summarise a sweep: speed, final quality and lock-in, grouped over seeds.

    python -m sims.attention_credit.analyze logs/attention_credit/<sweep> [--by rule,context_len]

Per task it reports, as mean ± standard error over seeds:

* ``t50``: first eval step at which, averaged over queries, the head that
  reads each query best holds half its mass on the answer (retrieve, local) or the task's excess loss is below half its initial value
  (average, where the answer mass saturates early). ``inf`` if never.
* ``excess``: final loss above the Bayes optimum, in nats.
* ``auc``: mean excess over all evals (after the decoy lock, if any), so it
  charges both slowness and the end. With ``lock_steps``, ``t50`` counts from
  the release of the lock.
* ``mass``/``decoy``: final routed mass on the answer keys and on decoy keys.
* ``ent``/``top``: final attention entropy and top-key mass, averaged over heads.

Lock-in uses the shared probe set: ``within`` is the mean per-head cosine
between a run's attention at 10% of training and at the end; ``across`` is the
mean cosine between two seeds' final heads after matching heads one-to-one.
The article's run-level stability is ``within > across``.

``--pair KEY=VALUE`` adds paired comparisons: each group's runs are matched by
seed to the runs with KEY=VALUE and otherwise the same group keys, and it
prints the mean paired difference ± its standard error and how many seeds
improved (lower excess, higher routed answer fraction), for each task's final
excess and AUC and for the total.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment

from .sparse import SPARSE_FIELDS
from .credit import PRESETS
from .model import ModelConfig
from .task import TASKS, TaskConfig
from .train import TrainConfig


def load(run_dir: Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return rows[0], [r for r in rows[1:] if r["kind"] == "eval"]


def flat_config(header: dict) -> dict:
    """The run's config, with fields added after it was made at their defaults
    (what the run used), so old and new runs group on the same keys."""
    out = {"rule": header["rule"], **dataclasses.replace(PRESETS["vanilla"], **header["spec"]).to_dict()}
    for part, cls in (("task", TaskConfig), ("model", ModelConfig), ("train", TrainConfig)):
        out.update(cls(**header[part]).to_dict())
    sparse = header.get("sparse") or {}  # None for every field of a dense run
    out.update({"sparse_" + k: sparse.get(k) for k in SPARSE_FIELDS})
    # A sparse arm with a credit rule inside its read (train.spec_from_args'
    # ``credit``): the rule alone does not name it.
    arm = header["rule"]
    vanilla = PRESETS["vanilla"].to_dict()
    if header.get("sparse") and header["spec"] != vanilla:
        arm += "+" + ",".join(f"{k}={out[k]}" for k in vanilla if out[k] != vanilla[k])
    out["arm"] = arm
    return out


def first_step(evals: list[dict], ok) -> float:
    for r in evals:
        if ok(r):
            return r["step"]
    return math.inf


def task_stats(evals: list[dict], task: str, lock_steps: int = 0) -> dict:
    """``lock_steps`` > 0 (the ratchet test) times t50 from the release of the
    decoy lock, over evals after it, so it measures how fast a rule switches."""
    final = evals[-1][task]
    free = [r for r in evals if r["step"] >= lock_steps]
    if task == "average":
        start = free[0][task]["excess"]
        t50 = first_step(free, lambda r: r[task]["excess"] < 0.5 * start) - lock_steps
    else:
        t50 = first_step(free, lambda r: r[task]["answer_mass_routed"] >= 0.5) - lock_steps
    out = {
        "t50": t50,
        "excess": final["excess"],
        "auc": sum(r[task]["excess"] for r in free) / len(free),
        "ent": final["entropy"],
        "top": final["top_mass"],
        "acc": final["acc"],
        "mass": final["answer_mass_routed"],
        "decoy": final["decoy_mass_routed"],
    }
    if "answer_selected" in final:  # sparse runs: final fraction of answer keys routed in
        out["sel"] = final["answer_selected"]
    return out


def mean_se(xs: list[float]) -> tuple[float, float]:
    finite = [x for x in xs if math.isfinite(x)]
    if len(finite) < len(xs):
        return math.inf, len(xs) - len(finite)  # se slot carries the count of never-reached seeds
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(var / len(xs))


def head_maps(probe_attn: torch.Tensor) -> torch.Tensor:
    """(B, H, Q, T) -> (H, B*Q*T) unit vectors."""
    maps = probe_attn.float().permute(1, 0, 2, 3).reshape(probe_attn.shape[1], -1)
    return maps / maps.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def lock_in(run_dirs: list[Path]) -> dict:
    finals, within = [], []
    for d in run_dirs:
        probes = torch.load(d / "probes.pt")["probe_attn"]
        steps = sorted(probes)
        early = steps[1] if len(steps) > 2 else steps[0]
        end = head_maps(probes[steps[-1]])
        within.append((head_maps(probes[early]) * end).sum(-1).mean().item())
        finals.append(end)
    across = []
    for x, y in itertools.combinations(finals, 2):
        sim = (x @ y.T).numpy()
        rows, cols = linear_sum_assignment(-sim)
        across.append(float(sim[rows, cols].mean()))
    return {"within": mean_se(within), "across": mean_se(across) if across else (math.nan, 0.0)}


def fmt(ms: tuple[float, float], digits: int = 3) -> str:
    m, se = ms
    if math.isinf(m):
        return f"inf({int(se)})"
    return f"{m:.{digits}f}±{se:.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", type=Path)
    p.add_argument("--by", default="", help="comma-separated config keys to group by; default: all keys that vary except seed")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--json", type=Path, default=None, help="also write the grouped summary here")
    p.add_argument("--curves", default="", help="task whose best-head answer mass to print per run over training")
    p.add_argument("--pair", default="", help="KEY=VALUE: compare every group with this one, paired by seed")
    args = p.parse_args()

    runs = []
    for d in sorted(args.sweep.iterdir()):
        if (d / "probes.pt").exists():
            header, evals = load(d)
            runs.append((d, flat_config(header), evals))
    if not runs:
        raise SystemExit(f"no finished runs in {args.sweep}")

    if args.curves:
        for d, cfg, evals in runs:
            stride = max(1, len(evals) // 10)
            pts = " ".join(f"{r['step']}:{r[args.curves]['answer_mass_routed']:.2f}" for r in evals[::stride])
            print(f"{d.name}\n   {pts}")

    if args.by:
        keys = args.by.split(",")
    else:
        all_keys = runs[0][1].keys()
        keys = [k for k in all_keys if k != "seed" and len({json.dumps(r[1][k]) for r in runs}) > 1]
    groups: dict[tuple, list] = defaultdict(list)
    for d, cfg, evals in runs:
        groups[tuple(cfg[k] for k in keys)].append((d, evals, cfg.get("lock_steps", 0)))

    tasks = args.tasks.split(",")
    summary = []
    for key, members in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        label = " ".join(f"{k}={v}" for k, v in zip(keys, key))
        print(f"\n== {label}  (n={len(members)})")
        entry = {"group": dict(zip(keys, key)), "n": len(members), "tasks": {}}
        totals = [m[1][-1]["total_excess"] for m in members]
        frees = [[r for r in m[1] if r["step"] >= m[2]] for m in members]
        total_auc = [sum(r["total_excess"] for r in f) / len(f) for f in frees]
        print(f"   total excess {fmt(mean_se(totals))}  auc {fmt(mean_se(total_auc))}")
        entry["total_excess"] = mean_se(totals)
        entry["total_auc"] = mean_se(total_auc)
        for t in tasks:
            stats = [task_stats(m[1], t, m[2]) for m in members]
            agg = {k: mean_se([s[k] for s in stats]) for k in stats[0]}
            entry["tasks"][t] = agg
            print(
                f"   {t:9s} t50 {fmt(agg['t50'], 0):>12s}  excess {fmt(agg['excess'])}  auc {fmt(agg['auc'])}"
                f"  acc {fmt(agg['acc'])}  mass {fmt(agg['mass'], 2)}  decoy {fmt(agg['decoy'], 2)}"
                f"  ent {fmt(agg['ent'], 2)}  top {fmt(agg['top'], 2)}"
                + (f"  sel {fmt(agg['sel'], 2)}" if "sel" in agg else "")
            )
        li = lock_in([m[0] for m in members])
        entry["lock_in"] = li
        print(f"   lock-in within {fmt(li['within'])}  across {fmt(li['across'])}")
        summary.append(entry)
    if args.pair:
        paired(runs, keys, tasks, *args.pair.split("=", 1))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1, default=str))


def final_metrics(evals: list[dict], tasks: list[str], lock_steps: int) -> dict[str, float]:
    """The per-run numbers a paired comparison reads."""
    out = {"total": evals[-1]["total_excess"]}
    free = [r for r in evals if r["step"] >= lock_steps]
    out["total_auc"] = sum(r["total_excess"] for r in free) / len(free)
    for t in tasks:
        stats = task_stats(evals, t, lock_steps)
        out[f"{t}"] = stats["excess"]
        out[f"{t}_auc"] = stats["auc"]
        if "sel" in stats:
            out[f"{t}_sel"] = stats["sel"]
    return out


def paired(runs: list, keys: list[str], tasks: list[str], key: str, value: str) -> None:
    """Paired-by-seed differences against the runs with ``key`` == ``value``."""
    if key not in keys:
        raise SystemExit(f"--pair key {key!r} is not a group key {keys}")
    i = keys.index(key)
    by_group: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for d, cfg, evals in runs:
        by_group[tuple(str(cfg[k]) for k in keys)][cfg["seed"]] = final_metrics(evals, tasks, cfg.get("lock_steps", 0))
    print(f"\n== paired against {key}={value}: mean difference ± SE (seeds improved / paired)")
    for group, seeds in sorted(by_group.items()):
        if group[i] == value:
            continue
        ref = by_group.get(group[:i] + (value,) + group[i + 1 :])
        if not ref:
            continue
        common = sorted(set(seeds) & set(ref))
        label = " ".join(f"{k}={v}" for k, v in zip(keys, group))
        cells = []
        for metric in seeds[common[0]]:
            if metric not in ref[common[0]]:
                continue
            diffs = [seeds[s][metric] - ref[s][metric] for s in common]
            m, se = mean_se(diffs)
            better = sum((d > 0) if metric.endswith("_sel") else (d < 0) for d in diffs)
            cells.append(f"{metric} {m:+.3f}±{se:.3f} ({better}/{len(diffs)})")
        print(f"   {label}\n      " + "\n      ".join(cells))


if __name__ == "__main__":
    main()
