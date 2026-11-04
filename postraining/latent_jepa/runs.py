"""Run directories for the latent JEPA stages: manifest bound to source and
parent hashes, canonical metrics.jsonl plus TensorBoard, and exact-resume
checkpoints whose SHA-256 travels into every derived stage."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import torch
from torch.utils.tensorboard import SummaryWriter

PACKAGE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes() -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(PACKAGE.glob("*.py"))}


def main_checkout() -> Path:
    """The repository's checkout, also from a source snapshot inside it."""
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=PACKAGE,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


def git_head() -> str:
    """The commit the code came from, which for a queued snapshot is the commit
    at submission rather than the checkout's current one."""
    snapshot = PACKAGE.parents[1] / "SNAPSHOT.json"
    if snapshot.exists():
        return json.loads(snapshot.read_text())["git_head"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def publish_once(path: Path, write: Callable[[BinaryIO], object]):
    """Write ``path`` once: ``write`` fills a temporary sibling, which is
    fsynced and then hard-linked into place. The link is the publication and
    fails if ``path`` exists (``FileExistsError``), so an existing file is
    never replaced and a reader never sees a partial one. The temporary name
    is fixed, so a crashed attempt's leftover is reclaimed by the next."""
    if path.exists():
        raise FileExistsError(f"{path}: a write-once file exists")
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_directory(path.parent)


def fsync_directory(path: Path):
    """Make the directory's entries (a rename's or link's) durable."""
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def warmup_cosine(step: int, total: int, warmup: int, floor: float = 0.1) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


class Run:
    """``contract`` is everything that must match on resume: stage, arguments
    that change the computation, configs, task, parent checkpoint hashes, and
    the package sources. A changed contract is rejected, never adapted.

    TensorBoard events go to ``tensorboard``, by default the run's own
    ``<run dir>/tensorboard``: the post-training dashboard reads
    ``postraining/runs/``, and the main checkout's ``tb_logs/`` belongs to
    pretraining, so a run refuses to write there. The location is recorded in
    the manifest and must not move on resume."""

    def __init__(self, directory: Path, contract: dict, tensorboard: Path | None = None):
        self.dir = Path(directory)
        self.tensorboard = Path(tensorboard or self.dir / "tensorboard").resolve()
        if self.tensorboard.is_relative_to((main_checkout() / "tb_logs").resolve()):
            raise SystemExit(f"{self.tensorboard}: tb_logs/ is the pretraining dashboard's, not a post-training run's")
        self.contract = {**contract, "sources": source_hashes()}
        manifest = self.dir / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["contract"] != self.contract:
                diff = sorted(k for k in set(saved["contract"]) | set(self.contract)
                              if saved["contract"].get(k) != self.contract.get(k))
                raise SystemExit(f"{self.dir}: contract changed on resume ({', '.join(diff)})")
            if saved["tensorboard"] != str(self.tensorboard):
                raise SystemExit(f"{self.dir}: TensorBoard directory moved on resume ({saved['tensorboard']})")
        else:
            self.dir.mkdir(parents=True, exist_ok=False)
            self.tensorboard.mkdir(parents=True, exist_ok=False)
            snapshot = self.dir / "source"
            snapshot.mkdir()
            for p in PACKAGE.glob("*.py"):
                shutil.copy2(p, snapshot / p.name)
            manifest.write_text(json.dumps({"contract": self.contract, "tensorboard": str(self.tensorboard),
                                            "git_head": git_head(),
                                            "torch": torch.__version__,
                                            "device": torch.cuda.get_device_name() if torch.cuda.is_available()
                                            else "cpu"}, indent=2, sort_keys=True))
        self.writer = SummaryWriter(str(self.tensorboard))
        self.metrics = open(self.dir / "metrics.jsonl", "a")
        self.samples = open(self.dir / "samples.jsonl", "a")

    def log(self, step: int, values: dict, kind: str = "train"):
        row = {"step": step, "kind": kind, **{k: float(v) for k, v in values.items()}}
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()
        for k, v in values.items():
            self.writer.add_scalar(f"{kind}/{k}", float(v), step)

    def scalars(self, step: int, tags: dict, kind: str, writer: SummaryWriter | None = None):
        """Main's convention (``postraining/train_latent_vapo.py``): each
        value under its full ``group/metric`` tag, no ``kind`` prefix in
        TensorBoard; ``kind`` labels the metrics.jsonl row. ``writer``: a
        TensorBoard run of its own for a phase on its own step axis (the
        run's by default)."""
        row = {"step": step, "kind": kind, **{k: float(v) for k, v in tags.items()}}
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()
        for k, v in tags.items():
            (writer or self.writer).add_scalar(k, float(v), step)

    def log_time(self, kind: str, bpb: float, train_seconds: float):
        """The repository's ``time/`` charts: ``time/<kind>_bpb`` against
        training seconds (evaluation excluded), so runs of different speed
        line up."""
        self.writer.add_scalar(f"time/{kind}_bpb", float(bpb), round(train_seconds))

    def log_samples(self, step: int, rows: list[dict]):
        for row in rows:
            self.samples.write(json.dumps({"step": step, **row}) + "\n")
        self.samples.flush()

    # -- checkpoints ------------------------------------------------------
    @property
    def latest(self) -> Path:
        return self.dir / "latest.pt"

    def save(self, state: dict, name: str = "latest.pt") -> str:
        """Atomic, durable write (fsynced before and after the rename);
        returns and records the file's SHA-256."""
        path = self.dir / name
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            torch.save({**state, "contract": self.contract}, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        fsync_directory(path.parent)
        digest = sha256_file(path)
        (self.dir / f"{name}.sha256").write_text(digest + "\n")
        return digest

    def publish(self, state: dict, name: str) -> str:
        """``save``'s file and SHA-256 sidecar, write-once (``publish_once``):
        an existing ``name`` raises ``FileExistsError`` and is left as it
        was. The checkpoint is published before its sidecar; ``seal``
        completes one whose writer stopped in between. Returns the SHA-256."""
        publish_once(self.dir / name, lambda f: torch.save({**state, "contract": self.contract}, f))
        return self.seal(name)

    def seal(self, name: str) -> str:
        """Publish the SHA-256 sidecar of the published file ``name``, write-once."""
        digest = sha256_file(self.dir / name)
        publish_once(self.dir / f"{name}.sha256", lambda f: f.write((digest + "\n").encode()))
        return digest

    def purge_after(self, step: int, kind_steps: dict[str, int] | None = None) -> int:
        """Drop the telemetry newer than a resumed checkpoint at ``step``, as
        main does on resume (``JsonlLogger.purge_after``, ``SummaryWriter``'s
        ``purge_step``): the continuing run logs those steps again.
        ``kind_steps`` gives the metrics.jsonl rows of a kind on a step axis of
        their own (and TensorBoard run: ``scalars``' ``writer``) their own
        checkpoint step. Returns the number of metrics.jsonl rows removed."""
        kind_steps = kind_steps or {}
        self.writer.close()
        self.metrics.close()
        path = self.dir / "metrics.jsonl"
        rows = path.read_text().splitlines(keepends=True)
        if rows and not rows[-1].endswith("\n"):
            rows = rows[:-1]  # a line cut short by the crash being resumed from
        kept = [r for r in rows if (row := json.loads(r))["step"] <= kind_steps.get(row["kind"], step)]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(kept))
        tmp.replace(path)
        self.writer = SummaryWriter(str(self.tensorboard), purge_step=step + 1)
        self.metrics = open(path, "a")
        return len(rows) - len(kept)

    def resume(self) -> dict | None:
        if not self.latest.exists():
            return None
        state = torch.load(self.latest, map_location="cpu", weights_only=False)
        if state["contract"] != self.contract:
            raise SystemExit(f"{self.latest}: checkpoint contract differs from the manifest")
        return state

    def close(self):
        self.writer.close()
        self.metrics.close()
        self.samples.close()


def load_parent(path: Path) -> tuple[dict, str]:
    """A finished stage's checkpoint and its verified SHA-256."""
    path = Path(path)
    digest = sha256_file(path)
    recorded = path.with_name(path.name + ".sha256")
    if not recorded.exists() or recorded.read_text().strip() != digest:
        raise SystemExit(f"{path}: SHA-256 does not match its recorded digest")
    return torch.load(path, map_location="cpu", weights_only=False), digest


def rng_state(generator: torch.Generator) -> dict:
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(), "data": generator.get_state()}


def set_rng_state(state: dict, generator: torch.Generator):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["data"])
