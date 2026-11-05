"""Train any registered pretraining family under the shared protocol.

Run through the snapshot submitter, which queues the job on mlq from an
immutable copy of the source, e.g.:

    .venv/bin/python scripts/snapshot_submit.py --name hnet_v2_unary -- \
      .venv/bin/python -m pretraining.train --family hnet --variant v2_unary \
      --name hnet_v2_unary --step-budget 280

Families are listed by `python -m families`.
"""

from __future__ import annotations

import argparse
import os
import sys

# Dynamic-shape families fragment the caching allocator without expandable
# segments (set before CUDA init).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from families import get_family
from pretraining.engine.loop import add_protocol_arguments, finalize_protocol_arguments, run


def parse_args(argv: list[str] | None = None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--family", required=True)
    known, _ = selector.parse_known_args(argv)
    family = get_family(known.family).pretrain()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[selector])
    add_protocol_arguments(p)
    family.add_arguments(p)
    args = p.parse_args(argv)
    family.finalize_args(args)
    finalize_protocol_arguments(args)
    return family, args


def main(argv: list[str] | None = None) -> None:
    family, args = parse_args(argv)
    run(family, args)


if __name__ == "__main__":
    main(sys.argv[1:])
