"""Fetch the OLMES-style task splits `pretraining/task_benchmark.py` reads, as JSONL.

Parquet goes into its own directory and only ever reaches this process as data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

FILES = {
    "allenai/ai2_arc": ("ARC-Easy", "ARC-Challenge"),
    "allenai/openbookqa": ("main",),
    "google/boolq": ("data",),
    "tau/commonsense_qa": ("data",),
    "Rowan/hellaswag": ("data",),
    "allenai/sciq": ("data",),
    "allenai/winogrande": ("winogrande_l",),
}


def fetch(repo: str, filename: str, root: Path) -> None:
    local = root / repo.replace("/", "__")
    path = Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=local))
    with path.with_suffix(".jsonl").open("w") as out:
        for row in pq.read_table(path).to_pylist():
            out.write(json.dumps(row, default=str) + "\n")
    path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/task_benchmark"))
    args = parser.parse_args()
    for repo, configs in FILES.items():
        for config in configs:
            for split in ("train", "validation"):
                fetch(repo, f"{config}/{split}-00000-of-00001.parquet", args.out)
    for split in ("train", "validation"):
        fetch("baber/piqa", f"piqa_{split}.parquet", args.out)


if __name__ == "__main__":
    main()
