"""A positive control for continuous thought: iterated permutation lookup,
as a byte corpus in the DeepMind episode format (``TextCorpus``), so the
token pretraining, the thought evaluation and its analysis run on it
unchanged.

A problem is a random single 12-cycle f on the letters ``a..l`` (written
as the string f(a) f(b) ... f(l)), a start letter x and a hop count n in
1..11; the answer is f^n(x):

    question  "f=dkajhbcglefi x=c n=9"   answer  "g"

Each hop is a content lookup the previous hop decides, so a single forward
pass of L layers follows about L hops unless it learns a parallel
(table-composing) shortcut. A chain of K slots adds K x L serial layers. The
modules are the hop counts (``iterate__hops_NN``), drawn uniformly per
problem, so accuracy against n traces each arm's serial frontier. f being
one cycle, f^n(x) is never x and every other letter is equally likely:
chance is 1/11 at every n, with no short-cycle shortcut (a general random
permutation makes "answer x" right 17-58% of the time at the larger n).

Problems are unique by (f, x, n) across all splits. There is no web text:
train with ``--dm-fraction 1``. The web streams hold one short EOT-separated
filler document, only because the corpus format requires them.

    python -m postraining.latent_jepa.build_iterate_corpus --out data/datasets/latent_iterate_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import vocab as V
from .text import sha256_file

SCHEMA = "latent_jepa_byte_corpus/v1"
GENERATOR = "iterated_cycle_lookup/v2"
LETTERS = "abcdefghijkl"
HOPS = tuple(range(1, len(LETTERS)))


def problems(rng: np.random.Generator, count: int) -> pd.DataFrame:
    """``count`` random problems (possibly repeating; deduplicated by the caller)."""
    k = len(LETTERS)
    order = np.argsort(rng.random((count, k)), axis=1)  # the cycle's visiting order
    perms = np.empty_like(order)
    np.put_along_axis(perms, order, np.roll(order, -1, axis=1), axis=1)
    starts = rng.integers(0, k, count)
    hops = np.asarray(HOPS)[rng.integers(0, len(HOPS), count)]
    position = starts.copy()
    rows = np.arange(count)
    answers = np.empty(count, dtype=np.int64)
    for step in range(1, max(HOPS) + 1):
        position = perms[rows, position]
        answers[hops == step] = position[hops == step]
    table = np.asarray(list(LETTERS))[perms]
    return pd.DataFrame({
        "question": ["f=" + "".join(t) + f" x={LETTERS[s]} n={n}" for t, s, n in zip(table, starts, hops)],
        "answer": [LETTERS[a] for a in answers],
        "module": [f"iterate__hops_{n:02d}" for n in hops]})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=8_000_000)
    ap.add_argument("--dev", type=int, default=33_000)
    ap.add_argument("--sealed", type=int, default=33_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    want = args.train + args.dev + args.sealed
    frame = problems(rng, int(want * 1.01) + 1000).drop_duplicates("question")
    if len(frame) < want:
        raise SystemExit("too few unique problems drawn")
    frame = frame.iloc[:want].reset_index(drop=True)
    frame["split"] = ["dev"] * args.dev + ["sealed"] * args.sealed + ["train"] * args.train
    frame["gradable"] = True
    frame["problem_id"] = [f"iterate{i}" for i in range(len(frame))]
    frame.to_parquet(args.out / "dm.parquet")
    filler = np.array([V.EOT, *b"filler"] * 64, dtype=np.uint16)
    np.save(args.out / "web_train.npy", filler)
    np.save(args.out / "web_val.npy", filler)
    outputs = {f: {"sha256": sha256_file(args.out / f), "bytes": (args.out / f).stat().st_size}
               for f in ("web_train.npy", "web_val.npy", "dm.parquet")}
    manifest = {"schema": SCHEMA, "vocab": V.Bytes().contract(), "outputs": outputs,
                "generator": {"schema": GENERATOR, "letters": LETTERS, "hops": list(HOPS), "seed": args.seed,
                              "splits": {"train": args.train, "dev": args.dev, "sealed": args.sealed},
                              "identity": "question (f, x, n), unique across splits"}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"rows": len(frame), "modules": frame["module"].value_counts().sort_index().to_dict()}))


if __name__ == "__main__":
    main()
