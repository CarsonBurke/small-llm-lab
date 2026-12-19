"""Run a grid of sim runs and summarise them.

    mlq submit --name calib_v1 --max-parallel-runs 1 --cwd "$PWD" -- \\
        .venv/bin/python -m sims.attention_credit.sweep --name calib_v1 --device cuda \\
        --grid '{"rule": ["vanilla"], "context_len": [128, 512], "seed": [0, 1]}' \\
        --set '{"train_embeddings": false, "n_cues": 256, "steps": 1500}'

Submit sweeps through mlq so they share the machine with other jobs. Points
that differ only in seed train together as one ensemble (model.py,
"Ensembles"), which is what fills a GPU: the model alone launches tiny
kernels. On ``--device cuda`` the ensembles go one after another in this
process; on ``cpu`` they go to a pool of ``--workers`` single-threaded
processes.

``--grid`` values are crossed; ``--set`` values apply to every run. Keys are
field names of TaskConfig, ModelConfig, TrainConfig, or ``rule``, ``beta``,
``marg_weight``, ``credit``, ``credit_beta`` (a sparse arm's credit rule). Each run writes ``logs/attention_credit/<name>/<run>/``; runs
whose directory already holds a final eval are skipped, so a sweep can be
extended without recomputing.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .credit import PRESETS
from .model import ModelConfig
from .task import TaskConfig
from .sparse import SparseSpec
from .train import TrainConfig, hide_gpu, run_ensemble, sparse_from_args, spec_from_args

ROOT = Path("logs/attention_credit")
SPEC_KEYS = ("rule", "beta", "marg_weight", "credit", "credit_beta")


def split_config(cfg: dict) -> tuple[TaskConfig, ModelConfig, TrainConfig, dict]:
    parts = []
    used = set(SPEC_KEYS)
    for cls in (TaskConfig, ModelConfig, TrainConfig):
        names = {f.name for f in dataclasses.fields(cls)}
        parts.append(cls(**{k: v for k, v in cfg.items() if k in names}))
        used |= names
    unknown = set(cfg) - used
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)}")
    spec_args = {k: cfg.get(k) for k in SPEC_KEYS}
    spec_args["rule"] = spec_args["rule"] or "vanilla"
    return (*parts, spec_args)


def run_name(point: dict) -> str:
    return "__".join(f"{k}={v}" for k, v in point.items())


def is_complete(out_dir: Path, cfg: dict, device: str = "cpu") -> bool:
    """Whether out_dir holds a finished run of exactly this config. A finished run
    of a different config under the same name is an error, not a cache hit."""
    metrics = out_dir / "metrics.jsonl"
    if not metrics.exists():
        return False
    lines = metrics.read_text().splitlines()
    header, last = json.loads(lines[0]), json.loads(lines[-1])
    task, model, train, spec_args = split_config(cfg)
    expected = {
        "rule": spec_args["rule"],
        "spec": spec_from_args(**spec_args).to_dict(),
        "task": task.to_dict(),
        "model": model.to_dict(),
        "train": train.to_dict(),
        "device": device,
    }
    # A field added after a run was made did not exist then, so the run used its
    # default: compare through the dataclasses rather than the raw dicts.
    stored = {
        "rule": header["rule"],
        "spec": dataclasses.replace(PRESETS["vanilla"], **header["spec"]).to_dict(),
        "task": TaskConfig(**header["task"]).to_dict(),
        "model": ModelConfig(**header["model"]).to_dict(),
        "train": TrainConfig(**header["train"]).to_dict(),
        # Runs from before the GPU path were all on cpu. Devices differ in float
        # rounding, so a seed-paired comparison must not mix them.
        "device": header.get("device", "cpu"),
    }
    # Sparse runs also store their router; dense headers have no "sparse" key.
    sparse = sparse_from_args(spec_args["rule"], spec_args["beta"])
    if sparse is not None or "sparse" in header:
        expected["sparse"] = sparse.to_dict() if sparse is not None else None
        stored["sparse"] = SparseSpec(**header["sparse"]).to_dict() if "sparse" in header else None
    done = last.get("kind") == "eval" and last.get("step") == train.steps and (out_dir / "probes.pt").exists()
    if done and stored != expected:
        raise ValueError(f"{out_dir} holds a finished run with a different config")
    return done


def run_group(cfg: dict, out_dirs: dict[int, str], device: str = "cpu") -> list[dict | Exception]:
    """Points that differ only in seed, trained as one ensemble (train.run_ensemble).
    ``cfg`` is the shared config; its seed, if any, is ignored."""
    task, model, train, spec_args = split_config(cfg)
    spec = spec_from_args(**spec_args)
    sparse = sparse_from_args(spec_args["rule"], spec_args["beta"])
    dirs = {seed: Path(out) for seed, out in out_dirs.items()}
    finals = run_ensemble(task, model, train, spec, dirs, spec_args["rule"], sparse, device)
    return [f if isinstance(f, Exception) else {"total_excess": f["total_excess"]} for f in finals]


def run_point(cfg: dict, out_dir: str, device: str = "cpu") -> dict:
    """One point, as an ensemble of one."""
    (result,) = run_group(cfg, {cfg.get("seed", 0): out_dir}, device)
    if isinstance(result, Exception):
        raise result
    return result


Group = tuple[dict, dict[int, str]]  # shared config, seed -> run directory


def group_jobs(jobs: list[tuple[dict, str]], max_members: int) -> list[Group]:
    """Jobs whose configs differ only in seed, in ensembles of at most ``max_members``."""
    groups: dict[str, list[tuple[dict, str]]] = {}
    for cfg, out in jobs:
        shared = {k: v for k, v in cfg.items() if k != "seed"}
        groups.setdefault(json.dumps(shared, sort_keys=True), []).append((cfg, out))
    out_groups = []
    for members in groups.values():
        for i in range(0, len(members), max_members):
            chunk = members[i : i + max_members]
            out_groups.append((chunk[0][0], {cfg.get("seed", 0): out for cfg, out in chunk}))
    return out_groups


def run_jobs(groups: list[Group], device: str, workers: int) -> list[str]:
    """Run every group, recording failures rather than stopping: one diverging
    rule or seed should not stop the grid. Returns the failed run directories."""
    failed = []

    def report(out_dirs: dict[int, str], result) -> None:
        results = [result] * len(out_dirs) if isinstance(result, Exception) else result
        for out, res in zip(out_dirs.values(), results):
            if isinstance(res, Exception):
                failed.append(out)
                Path(out).mkdir(parents=True, exist_ok=True)
                (Path(out) / "FAILED").write_text(f"{type(res).__name__}: {res}\n")
                print(Path(out).name, "FAILED", type(res).__name__, res, flush=True)
            else:
                print(Path(out).name, json.dumps(res), flush=True)

    if device == "cuda":
        for cfg, out_dirs in groups:
            try:
                result = run_group(cfg, out_dirs, device)
            except Exception as exc:
                result = exc
            report(out_dirs, result)
        return failed
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(run_group, cfg, out_dirs): out_dirs for cfg, out_dirs in groups}
        for fut in as_completed(futures):
            try:
                result = fut.result()
            except Exception as exc:
                result = exc
            report(futures[fut], result)
    return failed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--grid", type=json.loads, required=True)
    p.add_argument("--set", dest="fixed", type=json.loads, default={})
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cuda only inside an mlq job")
    p.add_argument("--workers", type=int, default=2, help="cpu pool size; ignored on cuda")
    p.add_argument("--max-members", type=int, default=16,
                   help="most seeds trained together as one ensemble (see model.py, \"Ensembles\")")
    args = p.parse_args()
    if args.device == "cpu":
        hide_gpu()  # before the pool starts, so workers inherit it

    sweep_dir = ROOT / args.name
    sweep_dir.mkdir(parents=True, exist_ok=True)
    keys = list(args.grid)
    jobs = []
    for values in itertools.product(*(args.grid[k] for k in keys)):
        point = dict(zip(keys, values))
        cfg = {"threads": 1, **args.fixed, **point}
        split_config(cfg)  # fail before launching anything
        out_dir = sweep_dir / run_name(point)
        if is_complete(out_dir, cfg, args.device):
            continue
        if out_dir.exists():
            for f in out_dir.iterdir():
                f.unlink()  # an interrupted or failed run: its partial output is not a result
        jobs.append((cfg, str(out_dir)))
    with (sweep_dir / "invocations.jsonl").open("a") as f:
        f.write(json.dumps({"grid": args.grid, "set": args.fixed}) + "\n")
    print(f"{len(jobs)} runs to do in {sweep_dir}", flush=True)
    failed = run_jobs(group_jobs(jobs, args.max_members), args.device, args.workers)
    if failed:
        raise SystemExit(f"{len(failed)} runs failed; see their FAILED files")


if __name__ == "__main__":
    main()
