#!/usr/bin/env python3
"""Where an H-Net training step's time and memory go, on the real data path.

Queue it through mlq. `free_step_ms` runs without added synchronization, so it is
the real figure; the rest are synchronized splits for comparing parts. It measures
after a warmup, since a router's capacity at init is not what training settles on.

    .venv/bin/python scripts/snapshot_submit.py --name hnet_profile --priority 1 -- \
      .venv/bin/python scripts/profile_hnet.py --variants v1 v2_unary --microbatches 12 24
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from pretraining.engine import data as hdata
from pretraining.engine.optim import OptimizerConfig, build_optimizers, set_schedule
from pretraining.hnet.family import HNetFamily
from pretraining.hnet.model import build_model, initialize
from pretraining.hnet.variants import VARIANTS

SEQ_LEN = 8192
ROWS_PER_STEP = 216
SCHEDULE_STEPS = 2000
SCHEDULE_PER_STEP = 4  # a 600 s run takes about 500 steps through the schedule


def synced_seconds(fn) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def median_ms(seconds: list[float]) -> float:
    return 1000 * statistics.median(seconds)


def profile(variant: str, microbatch: int, warmup: int, measured: int) -> dict:
    torch.cuda.reset_peak_memory_stats()
    model = build_model(replace(VARIANTS[variant], seq_len=SEQ_LEN)).cuda()
    initialize(model, 1337)
    family = HNetFamily()
    partition = family.partition(model, None)
    optimizers = build_optimizers(model, partition.lookup, partition.head, OptimizerConfig(), partition.lr_scale)
    model.prepare("cuda", lengths=(SEQ_LEN,))
    family.compile(model)
    stream = hdata.ContiguousStream(hdata.BYTE_DATA, ROWS_PER_STEP, SEQ_LEN)
    accum = ROWS_PER_STEP // microbatch
    index = 0

    def gradients(inputs, targets) -> None:
        for micro in range(accum):
            rows = slice(micro * microbatch, (micro + 1) * microbatch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(inputs[rows], targets[rows])
            (nll.sum() + model.aux_scale * aux.sum()).backward()

    def update() -> None:
        for optimizer in optimizers:
            optimizer.step()
        model.zero_grad(set_to_none=True)

    def schedule() -> None:
        nonlocal index
        set_schedule(optimizers, min(index * SCHEDULE_PER_STEP, SCHEDULE_STEPS - 1), SCHEDULE_STEPS, 0.03)
        index += 1

    def step() -> None:
        schedule()
        gradients(*stream.next_batch())
        update()

    model.collect_stats = False
    for _ in range(warmup):
        step()
    graphs = model.graphs_compiled()
    free = [synced_seconds(step) for _ in range(measured)]
    model.collect_stats = True
    with_stats = [synced_seconds(step) for _ in range(measured)]
    model.collect_stats = False
    data, grads, optimizer = [], [], []
    for _ in range(measured):
        schedule()
        batch = []
        data.append(synced_seconds(lambda: batch.extend(stream.next_batch())))
        grads.append(synced_seconds(lambda: gradients(*batch)))
        optimizer.append(synced_seconds(update))
    inputs, targets = stream.next_batch()
    components = family.component_timing(model, inputs[:microbatch], targets[:microbatch])
    traces = model.last_trace
    return {
        "variant": variant,
        "microbatch": microbatch,
        "free_step_ms": median_ms(free),
        "free_step_with_stats_ms": median_ms(with_stats),
        "data_ms": median_ms(data),
        "gradients_ms": median_ms(grads),
        "optimizer_ms": median_ms(optimizer),
        "components_of_one_microbatch": {k: round(v, 2) for k, v in components.items()},
        "capacities": [t.capacity for t in traces],
        "stage_end_rates": [((t.ends & t.valid).sum() / t.valid.sum()).item() for t in traces],
        "graphs_after_warmup": graphs,
        "graphs_while_measuring": model.graphs_compiled() - graphs,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=["v1", "v2_unary"], choices=sorted(VARIANTS))
    parser.add_argument("--microbatches", nargs="+", type=int, default=[12, 24])
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--measured", type=int, default=10)
    args = parser.parse_args()
    for variant in args.variants:
        for microbatch in args.microbatches:
            try:
                record = profile(variant, microbatch, args.warmup, args.measured)
            except torch.cuda.OutOfMemoryError as error:
                record = {"variant": variant, "microbatch": microbatch, "out_of_memory": str(error)}
            print(json.dumps(record), flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
