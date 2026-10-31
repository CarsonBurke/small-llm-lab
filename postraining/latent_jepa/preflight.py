"""Run an ``rl.py`` command's real path for two updates before it takes a queue slot (CUDA; queue it through
mlq): real parser, pretrain, corpus and batch shapes, in a scratch run directory, ending with peak memory. Every
other flag is the command's own, so what passes here is what will launch. A validity check, not evidence.

Usage: python -m postraining.latent_jepa.preflight --run-dir RUN ... (the rl.py arguments, unchanged)"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

from .rl import main as rl_main

OVERRIDDEN = {"--run-dir": 1, "--tensorboard": 1, "--iters": 1, "--bench-every": 1, "--milestone-iters": 1,
              "--plateau-window": 1}
UPDATES = 2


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


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    with tempfile.TemporaryDirectory(prefix="rl_preflight_", dir="/var/tmp") as scratch:
        rl_main(scratch_argv(argv, Path(scratch) / "run"))
    peak, total = torch.cuda.max_memory_reserved(), torch.cuda.get_device_properties(0).total_memory
    print(json.dumps({"preflight": "pass", "updates": UPDATES, "peak_reserved_gib": round(peak / 2**30, 2),
                      "device_gib": round(total / 2**30, 2)}))


if __name__ == "__main__":
    main()
