#!/usr/bin/env python3
"""Queue a job on mlq from an immutable, content-addressed copy of the source.

This is what replaces per-experiment worktrees. A queued job often starts hours
after it is submitted, and a long one reads modules lazily while the checkout
keeps moving. So instead of running from the checkout, a job runs from a
read-only snapshot of the tracked and untracked-but-not-ignored source, and only
the mutable artifact directories (`SHARED`) are symlinked back to the checkout.
Parallel lines of research then live on main as families and variants, not as
branches, and an old run's exact code is one directory away.

    .venv/bin/python scripts/snapshot_submit.py --name hnet_v2_unary -- \
      .venv/bin/python -m pretraining.train --family hnet --variant v2_unary \
      --name hnet_v2_unary --time-budget 600

The snapshot directory name is the digest of its contents, so identical source
reuses one snapshot, and `SNAPSHOT.json` plus `SHA256SUMS` travel with it. The
job's manifest can read `SNAPSHOT.json` from its working directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STORE = REPO / ".snapshots"
# Mutable artifact locations a job reads and writes in place. Everything here
# is excluded from the digest: a new checkpoint must not change code identity.
SHARED = (
    ".venv",
    "ablation_results",
    "data",
    "final_model.int8.ptz",
    "final_model.pt",
    "logs",
    "modded-nanogpt",
    "postraining/data",
    "postraining/minicpm5_runs",
    "postraining/readiness",
    "postraining/runs",
    "reports",
    "tb_logs",
)
# Per-user agent state, which changes without the code changing.
LOCAL_STATE = (".claude",)
# Tracked data files are artifacts too; source trees must stay cheap to copy.
MAX_FILE_BYTES = 4 * 1024 * 1024


def source_files(root: Path) -> list[Path]:
    """Tracked plus untracked-not-ignored files, relative, sorted, skipping
    deletions from the worktree and anything under `SHARED`."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, capture_output=True, check=True,
    ).stdout
    files = set()
    for raw in listed.split(b"\0"):
        if not raw:
            continue
        relative = Path(os.fsdecode(raw))
        if any(relative == Path(s) or Path(s) in relative.parents for s in (*SHARED, *LOCAL_STATE)):
            continue
        path = root / relative
        if path.is_symlink() or not path.is_file():
            continue
        files.add(relative)
    return sorted(files)


def digest_files(root: Path, files: list[Path]) -> tuple[str, list[tuple[str, Path]]]:
    """(tree digest, per-file sha256). Paths and the executable bit count."""
    tree = hashlib.sha256()
    sums = []
    for relative in files:
        path = root / relative
        size = path.stat().st_size
        if size > MAX_FILE_BYTES and relative.suffix != ".py":
            # A large artifact: its path and identity count, its bytes are linked.
            digest = "large:" + str(size) + ":" + str(int(path.stat().st_mtime_ns))
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        executable = bool(path.stat().st_mode & stat.S_IXUSR)
        tree.update(f"{relative}\0{digest}\0{int(executable)}\n".encode())
        sums.append((digest, relative))
    return tree.hexdigest(), sums


def build_snapshot(root: Path = REPO, store: Path = STORE) -> Path:
    """The snapshot of ``root``'s current source, created if it is new."""
    files = source_files(root)
    digest, sums = digest_files(root, files)
    target = store / digest[:20]
    if target.exists():
        if not (target / "SNAPSHOT.json").exists():
            raise RuntimeError(f"{target} exists without SNAPSHOT.json: an interrupted build; remove it")
        return target
    # Build under a temporary name so a crash cannot publish a partial tree.
    partial = store / f".partial-{digest[:20]}-{os.getpid()}"
    partial.mkdir(parents=True)
    for (file_digest, relative) in sums:
        destination = partial / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if file_digest.startswith("large:"):
            destination.symlink_to(root / relative)
        else:
            shutil.copy2(root / relative, destination)
    for shared in SHARED:
        source = root / shared
        link = partial / shared
        if not source.exists():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=root, capture_output=True, text=True, check=True).stdout
    (partial / "SHA256SUMS").write_text("".join(f"{d}  {r}\n" for d, r in sums))
    (partial / "SNAPSHOT.json").write_text(
        json.dumps(
            {
                "digest": digest,
                "git_head": head,
                "git_dirty": bool(status.strip()),
                "git_status": status.splitlines(),
                "created_unix": int(time.time()),
                "source_root": str(root),
                "files": len(sums),
            },
            indent=2,
        )
        + "\n"
    )
    for path in sorted(partial.rglob("*"), reverse=True):
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    # A same-parent rename needs write access to the parent only.
    partial.chmod(partial.stat().st_mode & ~stat.S_IWUSR)
    partial.rename(target)
    return target


def verify_snapshot(snapshot: Path) -> None:
    """Refuse a tree that no longer matches its own checksums."""
    for line in (snapshot / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if digest.startswith("large:"):
            continue
        actual = hashlib.sha256((snapshot / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f"snapshot {snapshot.name} was modified: {relative}")


def mlq_command(snapshot: Path, name: str, passthrough: list[str], command: list[str]) -> list[str]:
    return ["mlq", "submit", "--name", name, "--cwd", str(snapshot), "--max-parallel-runs", "1", *passthrough, "--", *command]


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: snapshot_submit.py --name NAME [mlq options] -- COMMAND...")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true", help="build the snapshot and print the mlq command")
    args, passthrough = parser.parse_known_args(argv[:split])
    args.passthrough = passthrough
    return args, argv[split + 1 :]


def main(argv: list[str] | None = None) -> None:
    args, command = parse_args(argv)
    if not command:
        raise SystemExit("no command after --")
    snapshot = build_snapshot()
    verify_snapshot(snapshot)
    full = mlq_command(snapshot, args.name, args.passthrough, command)
    print(f"snapshot {snapshot}", flush=True)
    if args.dry_run:
        print(" ".join(full))
        return
    subprocess.run(full, check=True)


if __name__ == "__main__":
    main()
