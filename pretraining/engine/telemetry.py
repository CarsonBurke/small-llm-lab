"""Canonical metric stream and run-environment records."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter


class MetricLog:
    """Canonical JSONL plus TensorBoard: ``<kind>/<key>`` against step, and
    the repository's ``time/`` charts (train and val BPB against training
    seconds, evaluation excluded) so runs of different speed line up."""

    def __init__(self, run_dir: Path, tb_dir: Path):
        self.path = run_dir / "metrics.jsonl"
        self.writer = SummaryWriter(str(tb_dir))
        self.train_seconds = 0.0

    def write(self, kind: str, step: int, values: dict) -> None:
        if kind == "train":
            self.train_seconds = values["train_seconds"]
        if kind in ("train", "val"):
            values = {**values, "train_seconds": self.train_seconds}
            self.writer.add_scalar(f"time/{kind}_bpb", values["bpb"], round(self.train_seconds))
        record = {"type": kind, "step": step, **values}
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        for key, value in values.items():
            if isinstance(value, str):
                self.writer.add_text(f"{kind}/{key}", "    " + value.replace("\n", "\n    "), step)
            elif isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(f"{kind}/{key}", value, step)
        self.writer.flush()


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def gpu_neighbors() -> dict:
    """Other processes holding memory on the GPU, so a contended timing is
    visible in the record (a co-resident game slowed every part by 25-30%)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"gpu_neighbors": "unavailable"}
    others = []
    for line in out.strip().splitlines():
        # Process names are command lines and may contain commas; memory may
        # be "[N/A]" on some platforms.
        pid, rest = line.split(",", 1)
        name, mib = (field.strip() for field in rest.rsplit(",", 1))
        if pid.strip() != str(os.getpid()):
            others.append((Path(name.split()[0]).name if name else "?", int(mib) if mib.isdigit() else 0))
    return {
        "gpu_neighbor_mib": sum(mib for _, mib in others),
        "gpu_neighbors": ", ".join(f"{name}:{mib}" for name, mib in sorted(others, key=lambda o: -o[1])),
    }


def component_grad_norms(model: nn.Module) -> dict:
    """Per top-level module, or per ``model.grad_group(name)`` if it defines one."""
    group = getattr(model, "grad_group", lambda name: name.split(".")[0])
    groups: dict[str, list[Tensor]] = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            groups.setdefault(group(name), []).append(p.grad.float().norm())
    return {f"grad_norm_{k}": torch.stack(v).norm().item() for k, v in groups.items()}
