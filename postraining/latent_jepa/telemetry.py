"""Deferred scalar telemetry: an iteration's tags hold device tensors until
one read.

An RL iteration logs a few hundred scalars. Reading each with ``float(t)``
blocks the host until the device has drained everything queued before it,
so every read stalls the launch pipeline and leaves the GPU idle while the
host refills it. Instead a tag's value may be a 0-D tensor (or a
``HostReduce`` of several), and ``resolve`` reads every tensor of the dict
in one device-to-host copy.

The values are bitwise those of the eager reads: a float tensor resolves to
``float(t)`` (its exact float64 value; float32 and float64 widen exactly),
an integer tensor to ``int(t)``, a bool to ``float(t)``, and a
``HostReduce`` applies its host function to the exact values of its parts,
so a Python-side accumulation (``sum`` of per-parameter reads) runs in the
same order on the same numbers.

``to_device`` moves a host tensor to the device without a host sync: a
blocking copy synchronizes the stream (``Copy.cu``), the pinned one does
not, and the caching host allocator keeps the pinned buffer alive until the
copy has run."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class HostReduce:
    """A tag finished on the host: ``finish`` of the exact float values of
    ``parts`` (0-D tensors, in order)."""

    parts: tuple[Tensor, ...]
    finish: Callable[[list[float]], float]


def read(tensors: list[Tensor]) -> list[float]:
    """Every 0-D tensor's exact value as a Python float (integers exactly up
    to 2^53), in one device-to-host copy per device."""
    out: list[float | None] = [None] * len(tensors)
    groups: dict[tuple, list[int]] = {}
    for i, t in enumerate(tensors):
        if t.numel() != 1:
            raise ValueError(f"a deferred tag is a scalar, not shape {tuple(t.shape)}")
        groups.setdefault((t.device, t.dtype), []).append(i)
    by_device: dict[torch.device, list[tuple[list[int], Tensor]]] = {}
    for (device, dtype), index in groups.items():
        # One stack per dtype, then one widening: no per-scalar cast kernels.
        stacked = torch.stack([tensors[i].detach().reshape(()) for i in index]).to(torch.float64)
        by_device.setdefault(device, []).append((index, stacked))
    for device, parts in by_device.items():
        flat = torch.cat([s for _, s in parts]).cpu().tolist()
        at = 0
        for index, stacked in parts:
            for i, v in zip(index, flat[at:at + len(index)]):
                out[i] = v
            at += len(index)
    return out


def resolve(tags: dict) -> dict:
    """``tags`` with every tensor and ``HostReduce`` value read (one copy per
    device); other values pass through unchanged, in the same key order."""
    tensors, slots = [], []
    for key, value in tags.items():
        if isinstance(value, Tensor):
            slots.append((key, len(tensors), 1))
            tensors.append(value)
        elif isinstance(value, HostReduce):
            slots.append((key, len(tensors), len(value.parts)))
            tensors.extend(value.parts)
    values = read(tensors)
    out = dict(tags)
    for key, at, n in slots:
        value = tags[key]
        if isinstance(value, HostReduce):
            out[key] = value.finish(values[at:at + n])
        elif value.dtype.is_floating_point or value.dtype == torch.bool:
            out[key] = values[at]
        else:
            out[key] = int(values[at])
    return out


def to_device(x: Tensor, device) -> Tensor:
    """``x.to(device)`` without the blocking copy's stream sync (a host
    tensor goes through pinned memory, asynchronously); a tensor already on
    ``device`` (or with ``device`` None, as ``Tensor.to(None)``) is returned
    as it is."""
    if device is None:
        return x
    device = torch.device(device)
    if x.device == device:
        return x
    if x.device.type == "cpu" and device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True)
    return x.to(device)


def thread_count() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("Threads:"))


@contextmanager
def host_stage(record: dict, name: str, every: float = .1):
    """Writes to ``record[name]`` what the block cost this process's host: wall
    and CPU seconds, their ratio in cores, and the most threads seen."""
    done, peak = threading.Event(), [thread_count()]

    def sample():
        while not done.wait(every):
            peak[0] = max(peak[0], thread_count())

    watcher = threading.Thread(target=sample, daemon=True)
    wall, cpu = time.perf_counter(), time.process_time()
    watcher.start()
    try:
        yield
    finally:
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        done.set()
        watcher.join()
        record[name] = {"wall_s": wall, "cpu_s": cpu, "cores": cpu / wall, "peak_threads": peak[0]}


def host_budget(threads: int = 2) -> dict:
    """Binds torch's pools (call before its first parallel work), then returns the budget this process runs under: thread
    settings, and its cgroup's CPU limits, so a temporary queue cap reads with the timings it shaped. Torch's inter-op size
    is set once per process and fails afterwards, so a later call in the process (a second ``main``) asks only for a size
    it does not already have: one the pool cannot take still fails."""
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != threads:
        torch.set_num_interop_threads(threads)
    budget = {"torch_intra": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(), "cpus": os.cpu_count(),
              **{name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    with open("/proc/self/cgroup") as f:
        group = Path("/sys/fs/cgroup") / f.read().strip().split("::")[-1].lstrip("/")
    budget["cgroup"] = str(group)
    while group != Path("/sys/fs/cgroup"):
        for name in ("cpu.max", "cpu.weight"):
            if name not in budget and (group / name).exists() and (group / name).read_text().strip() not in ("max 100000", "100"):
                budget[name] = (group / name).read_text().strip()
        group = group.parent
    return budget
