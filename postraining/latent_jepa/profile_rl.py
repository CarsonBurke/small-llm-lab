"""Profile ``rl.main`` end to end, unmodified: torch.profiler steps on each
training iteration's ``Run.scalars(..., "train")`` call, so a window of
iterations after warm-up is traced with CPU and CUDA activity, and every
iteration's wall time is recorded.

  python -m postraining.latent_jepa.profile_rl --out DIR --wait 20 --active 10 -- <rl.py args>

Writes DIR/trace.json (Chrome trace), DIR/ops_cuda.txt and DIR/ops_cpu.txt
(operator tables), DIR/iterations.json (per-iteration wall seconds and the
run's own perf/* tags)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule

from . import rl
from .runs import Run


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wait", type=int, default=20, help="iterations before the traced window")
    ap.add_argument("--active", type=int, default=10)
    ap.add_argument("--stack", action="store_true", help="record Python stacks (slower)")
    ap.add_argument("rl_args", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rl_args = args.rl_args[1:] if args.rl_args[:1] == ["--"] else args.rl_args
    args.out.mkdir(parents=True, exist_ok=False)
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                   schedule=schedule(wait=args.wait, warmup=2, active=args.active, repeat=1),
                   record_shapes=False, with_stack=args.stack)
    rows, last = [], [None]
    scalars = Run.scalars

    def traced(self, step, tags, kind, *a, **kw):
        out = scalars(self, step, tags, kind, *a, **kw)
        if kind == "train":
            now = time.perf_counter()
            if last[0] is not None:
                rows.append({"step": step, "wall": now - last[0]} | {k: v for k, v in tags.items()
                                                                     if k.startswith("perf/")})
            last[0] = now
            prof.step()
        return out

    Run.scalars = traced
    with prof:
        rl.main(rl_args)
    Run.scalars = scalars
    prof.export_chrome_trace(str(args.out / "trace.json"))
    ka = prof.key_averages()
    (args.out / "ops_cuda.txt").write_text(ka.table(sort_by="cuda_time_total", row_limit=80))
    (args.out / "ops_cpu.txt").write_text(ka.table(sort_by="cpu_time_total", row_limit=80))
    (args.out / "iterations.json").write_text(json.dumps(rows, indent=1))
    steady = [r["wall"] for r in rows[args.wait:]]
    print(f"profiled: {len(rows)} iterations, steady mean {sum(steady) / max(1, len(steady)):.4f} s", flush=True)


if __name__ == "__main__":
    main()
