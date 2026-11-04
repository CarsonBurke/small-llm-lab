"""Do draft blocks beat K=0, on all prompts and on the modules hashed to them (CUDA; queue through mlq)?

Joins a ``--draft-credit specialist`` run's bench outcomes, which hold each prompt's per-block answers, with a K=0 checkpoint
read deterministically on the same panel. A prompt's specialist is the block its module hashes to."""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from .env import TextEnv, load_pretrained
from .think_attribution_probe import paired
from .think_necessity import policy_at

SCHEMA = "latent_draft_specialist_read/v1"
OUTCOMES = {"dev": "outcomes_dev_iter{}.jsonl", "sealed": "outcomes_sealed.jsonl"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--iteration", type=int, required=True, help="the run's final iteration, whose dev outcomes are read")
    ap.add_argument("--k0", type=Path, required=True)
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    actor, _, decoder, slots, _, iteration, digest = policy_at(pre, "k0", str(args.k0), args, device)
    env = TextEnv(corpus, pre.env.max_answer, think=slots)
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "k0": {"path": str(args.k0), "sha256": digest, "iteration": iteration}}
    rng = np.random.default_rng(0)
    for split, name in OUTCOMES.items():
        rows = [json.loads(line) for line in (args.run / name.format(args.iteration)).open()]
        episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(args.per_module, 0)
        if [r["question"] for r in rows] != list(episodes.questions):
            raise SystemExit(f"{split}: the run's outcomes are not this panel")
        with torch.inference_mode():
            k0 = np.concatenate([env.rollout(actor, decoder, episodes.select(np.arange(at, min(at + args.chunk, len(episodes))))).rewards.float().cpu().numpy()
                                 for at in range(0, len(episodes), args.chunk)])
        blocks = len(rows[0]["drafts"])
        owner = np.array([zlib.crc32(r["module"].encode()) % blocks for r in rows])
        right = np.array([[d == r["target"] for d in r["drafts"]] for r in rows], float)
        emit = np.array([r["reward"] for r in rows])
        specialist = right[np.arange(len(rows)), owner]
        report = {"n": len(rows), "k0": k0.mean(), "emit": emit.mean(), "specialist": specialist.mean(), "any_correct": right.max(1).mean(),
                  "specialist_minus_k0": paired(specialist, k0, rng), "emit_minus_k0": paired(emit, k0, rng),
                  "emit_minus_specialist": paired(emit, specialist, rng),
                  "by_block_minus_k0": [paired(right[:, b], k0, rng) for b in range(blocks)],
                  "rescue_given_k0_wrong": right[k0 == 0].mean(0).tolist(),
                  "any_rescue_given_k0_wrong": right[k0 == 0].max(1).mean(),
                  "owner_vs_other": [[right[owner == b, b].mean(), right[owner != b, b].mean()] for b in range(blocks)],
                  "identical": np.mean([len(set(r["drafts"])) == 1 for r in rows]),
                  "by_block_owned_minus_k0": [paired(right[owner == b, b], k0[owner == b], rng) for b in range(blocks)]}
        summary[split] = report
        print(split, json.dumps(report, default=float), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
