"""Expose an existing staged diagnostic's console progress and JSON results in TensorBoard.

This observer performs no model work and never changes or restarts the observed job.
Use it for already-running diagnostics; new diagnostics should write events directly.
"""

import argparse
import json
import math
from pathlib import Path
import re
import time

from torch.utils.tensorboard import SummaryWriter


def scalars(value, prefix="results"):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from scalars(item, f"{prefix}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from scalars(item, f"{prefix}/{index}")
    elif isinstance(value, (int, float)) and math.isfinite(value):
        yield prefix, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", type=int, required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--read-chunks", type=int, required=True)
    parser.add_argument("--idle-exit", type=float, default=1200)
    args = parser.parse_args()
    position, pending = 0, ""
    last_change = time.monotonic()
    with SummaryWriter(str(args.out), flush_secs=2) as writer:
        writer.add_text("observer/source", f"MLQ {args.job}; diagnostic progress from {args.log}. Results appear only after summary.json is written.")
        writer.add_scalar("job/id", args.job, 0)
        while time.monotonic() - last_change < args.idle_exit:
            with args.log.open() as stream:
                if args.log.stat().st_size < position:
                    position, pending = 0, ""
                stream.seek(position)
                chunk = stream.read()
                position = stream.tell()
            if chunk:
                last_change = time.monotonic()
                lines = (pending + chunk).split("\n")
                pending = lines.pop()
                for line in lines:
                    match = re.fullmatch(r"(chunk|read) (\d+) (\d+)", line.strip())
                    if match:
                        stage, count, elapsed = match.groups()
                        count, elapsed = int(count), int(elapsed)
                        total = args.chunks if stage == "chunk" else args.read_chunks
                        writer.add_scalar(f"progress/{stage}_completed", count, elapsed)
                        writer.add_scalar(f"progress/{stage}_fraction", count / total, elapsed)
                        writer.add_scalar("progress/elapsed_seconds", elapsed, elapsed)
                writer.flush()
            summary = args.out / "summary.json"
            if summary.exists():
                try:
                    data = json.loads(summary.read_text())
                except json.JSONDecodeError:
                    time.sleep(1)
                    continue
                for tag, value in scalars(data):
                    writer.add_scalar(tag, value, 0)
                writer.add_scalar("job/summary_available", 1, 0)
                writer.flush()
                return
            time.sleep(2)
        writer.add_text("observer/status", "Observer timed out waiting for output; this does not establish the job outcome.")


if __name__ == "__main__":
    main()
