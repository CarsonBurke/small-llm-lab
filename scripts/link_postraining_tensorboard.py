"""Make post-training TensorBoard events that were written under the
pretraining dashboard's ``tb_logs/<run>`` discoverable by the post-training
dashboard, which reads ``postraining/runs/``.

For every ``postraining/runs/<run>`` whose events sit in ``tb_logs/<run>``
(the manifest's recorded ``tensorboard`` path, or a same-named directory), each
event file is hard-linked into ``postraining/runs/<run>/tensorboard/`` at the
same relative path. A hard link is a real file sharing the inode: nothing is
moved, no bytes are copied, the manifest's recorded path stays true, and an
active writer's appends show up in both places. Idempotent; rerun it after a
misrouted run starts so newly created event files are linked too.

    python scripts/link_postraining_tensorboard.py [--root REPO] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def misrouted(root: Path) -> list[tuple[Path, Path]]:
    """(source events directory under tb_logs, destination run tensorboard directory)."""
    tb_logs, runs = (root / "tb_logs").resolve(), root / "postraining" / "runs"
    out = []
    for run in sorted(p for p in runs.iterdir() if p.is_dir()):
        source = None
        manifest = run / "manifest.json"
        if manifest.exists():
            recorded = json.loads(manifest.read_text()).get("tensorboard")
            if recorded and Path(recorded).resolve().is_relative_to(tb_logs):
                source = Path(recorded).resolve()
        if source is None and (tb_logs / run.name).is_dir():
            source = tb_logs / run.name
        if source is not None and source.is_dir() and not source.is_symlink():
            out.append((source, run / "tensorboard"))
    return out


def link(source: Path, destination: Path, dry_run: bool) -> tuple[int, int]:
    """Hard-link every event file; returns (linked now, already linked)."""
    new = present = 0
    for path in sorted(source.rglob("events.out.tfevents.*")):
        target = destination / path.relative_to(source)
        if target.exists():
            if not os.path.samefile(path, target):
                raise SystemExit(f"{target} exists and is not {path}")
            present += 1
            continue
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target)
        new += 1
    return new, present


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    for source, destination in misrouted(args.root.resolve()):
        if destination.exists() and not destination.is_dir():
            raise SystemExit(f"{destination} exists and is not a directory")
        new, present = link(source, destination, args.dry_run)
        print(f"{destination}: {new} linked, {present} present (from {source})")


if __name__ == "__main__":
    main()
