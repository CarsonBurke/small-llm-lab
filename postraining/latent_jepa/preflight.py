"""Run an ``rl.py`` command's real path for a few updates before it takes a queue slot (CUDA; queue it through
mlq): real parser, pretrain, corpus and batch shapes, in a scratch run directory, ending with peak memory and the
wall clock the full command would take, which must fit the queue limit. Every other flag is the command's own, so
what passes here is what will launch. A validity check, not evidence.

Usage: python -m postraining.latent_jepa.preflight --run-dir RUN ... (the rl.py arguments, unchanged)"""

from __future__ import annotations

import json
import sys
import statistics
import tempfile
import time
from pathlib import Path

import torch

from .rl import main as rl_main
from .rl import parse_args

OVERRIDDEN = {"--run-dir": 1, "--tensorboard": 1, "--iters": 1, "--bench-every": 1, "--milestone-iters": 1,
              "--plateau-window": 1}
UPDATES = 12
LIMIT_MINUTES = 15


def scratch_argv(argv: list[str], run_dir: Path) -> list[str]:
    """``argv`` with its run directory and length replaced; its science flags stay as written."""
    if "--resume" in argv:
        raise SystemExit("preflight checks a fresh launch")
    kept, i = [], 0
    while i < len(argv):
        name = argv[i].split("=", 1)[0]
        if name in OVERRIDDEN:
            i += 1 if "=" in argv[i] else 1 + OVERRIDDEN[name]
            continue
        kept.append(argv[i])
        i += 1
    return kept + ["--run-dir", str(run_dir), "--iters", str(UPDATES), "--bench-every", str(UPDATES), "--plateau-window", "0"]


def projected_minutes(clock: list[float], wall: float, iters: int, bench_every: int) -> float:
    """From a scratch run's training clock and wall: its median iteration for the full length, and everything
    outside the training clock (startup, and the two benches every scratch run holds), scaled by the bench count."""
    iteration = statistics.median(b - a for a, b in zip(clock, clock[1:]))
    benches = iters // bench_every + 1
    return (iteration * iters + (wall - clock[-1]) * benches / 2) / 60


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    full = parse_args(argv)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rl_preflight_", dir="/var/tmp") as scratch:
        rl_main(scratch_argv(argv, Path(scratch) / "run"))
        rows = [json.loads(line) for line in (Path(scratch) / "run/metrics.jsonl").open()]
    wall = time.perf_counter() - start
    clock = [r["perf/train_seconds"] for r in rows if "perf/train_seconds" in r]
    minutes = projected_minutes(clock, wall, full.iters, full.bench_every)
    peak, total = torch.cuda.max_memory_reserved(), torch.cuda.get_device_properties(0).total_memory
    print(json.dumps({"updates": UPDATES, "peak_reserved_gib": round(peak / 2**30, 2), "device_gib": round(total / 2**30, 2),
                      "projected_minutes": round(minutes, 1), "limit_minutes": LIMIT_MINUTES}))
    if minutes > LIMIT_MINUTES:
        raise SystemExit("the full command does not fit the queue limit")


if __name__ == "__main__":
    main()
