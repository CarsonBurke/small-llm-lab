"""Profile ``rl.main`` end to end, unmodified. Every training iteration's
``Run.scalars(..., "train")`` call marks an iteration boundary, so each
iteration's wall time (including its scalars I/O) is recorded, and a window
of iterations after warm-up is instrumented in one of three modes:

- ``trace``: torch.profiler with CPU and CUDA activity (``--stack`` adds
  Python stacks): DIR/trace.json (Chrome trace), DIR/ops_cuda.txt and
  DIR/ops_cpu.txt (operator tables).
- ``syncs``: CUDA sync debug mode, every host synchronization a CUDA op
  forces (``.item()``, ``float(t)``, device-to-host copies, ``nonzero``,
  boolean indexing) counted by its Python call site: DIR/syncs.json.
- ``wall``: no instrumentation; the A/B timing of the unprofiled run.

  python -m postraining.latent_jepa.profile_rl --out DIR --mode syncs --wait 20 --active 10 -- <rl.py args>

DIR/iterations.json holds the per-iteration wall seconds and the run's own
perf/* tags in every mode."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import traceback
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule

from . import rl
from .runs import Run

PACKAGE = str(Path(__file__).resolve().parent)


class SyncSites:
    """Counts CUDA host syncs by call site while ``active``: the innermost
    frame in this package (file:line function) and the ``rl.py`` frame of
    the training loop that reached it."""

    def __init__(self):
        self.inner, self.outer, self.pairs = Counter(), Counter(), Counter()
        self.active = False

    def record(self):
        frames = [f for f in traceback.extract_stack()[:-2]
                  if f.filename.startswith(PACKAGE) and not f.filename.endswith("profile_rl.py")]
        if not frames:
            key_inner = key_outer = "<outside the package>"
        else:
            key_inner = f"{Path(frames[-1].filename).name}:{frames[-1].lineno} {frames[-1].name}"
            loop = [f for f in frames if f.filename.endswith("rl.py") and f.name == "main"]
            f = loop[-1] if loop else frames[0]
            key_outer = f"{Path(f.filename).name}:{f.lineno} {f.name}"
        self.inner[key_inner] += 1
        self.outer[key_outer] += 1
        self.pairs[f"{key_outer} <- {key_inner}"] += 1

    @contextmanager
    def hooked(self):
        with warnings.catch_warnings():  # restores the filters and showwarning on exit
            show = warnings.showwarning

            def showwarning(message, category, filename, lineno, file=None, line=None):
                if self.active and "synchroniz" in str(message):
                    self.record()
                    return
                show(message, category, filename, lineno, file, line)

            warnings.simplefilter("always")
            warnings.showwarning = showwarning
            try:
                yield
            finally:
                torch.cuda.set_sync_debug_mode(0)

    def set(self, on: bool):
        self.active = on
        torch.cuda.set_sync_debug_mode(1 if on else 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("trace", "syncs", "wall"), default="trace")
    ap.add_argument("--wait", type=int, default=20, help="iterations before the instrumented window")
    ap.add_argument("--active", type=int, default=10)
    ap.add_argument("--stack", action="store_true", help="record Python stacks (trace mode; slower)")
    ap.add_argument("rl_args", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rl_args = args.rl_args[1:] if args.rl_args[:1] == ["--"] else args.rl_args
    args.out.mkdir(parents=True, exist_ok=False)
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                   schedule=schedule(wait=args.wait, warmup=2, active=args.active, repeat=1),
                   record_shapes=False, with_stack=args.stack) if args.mode == "trace" else None
    syncs = SyncSites() if args.mode == "syncs" else None
    rows, last, count = [], [None], [0]
    scalars = Run.scalars

    def traced(self, step, tags, kind, *a, **kw):
        out = scalars(self, step, tags, kind, *a, **kw)
        if kind == "train":
            now = time.perf_counter()
            if last[0] is not None:
                rows.append({"step": step, "wall": now - last[0]} | {k: v for k, v in tags.items()
                                                                     if k.startswith("perf/")})
            last[0] = now
            count[0] += 1
            if prof is not None:
                prof.step()
            if syncs is not None:
                # The window: iterations wait + 1 .. wait + active, each from its start.
                syncs.set(args.wait <= count[0] < args.wait + args.active)
        return out

    Run.scalars = traced
    try:
        if prof is not None:
            with prof:
                rl.main(rl_args)
        elif syncs is not None:
            with syncs.hooked():
                rl.main(rl_args)
        else:
            rl.main(rl_args)
    finally:
        Run.scalars = scalars
    if prof is not None:
        prof.export_chrome_trace(str(args.out / "trace.json"))
        ka = prof.key_averages()
        (args.out / "ops_cuda.txt").write_text(ka.table(sort_by="cuda_time_total", row_limit=80))
        (args.out / "ops_cpu.txt").write_text(ka.table(sort_by="cpu_time_total", row_limit=80))
    if syncs is not None:
        per = max(1, args.active)
        (args.out / "syncs.json").write_text(json.dumps({
            "iterations": args.active, "per_iteration_total": sum(syncs.inner.values()) / per,
            "by_loop_site": {k: v / per for k, v in syncs.outer.most_common()},
            "by_inner_site": {k: v / per for k, v in syncs.inner.most_common()},
            "by_pair": {k: v / per for k, v in syncs.pairs.most_common()}}, indent=1))
    (args.out / "iterations.json").write_text(json.dumps(rows, indent=1))
    steady = [r["wall"] for r in rows[args.wait:]]
    if steady:
        print(f"{args.mode}: {len(rows)} iterations, steady (after {args.wait}) mean "
              f"{statistics.mean(steady):.4f} s, median {statistics.median(steady):.4f} s", flush=True)


if __name__ == "__main__":
    main()
