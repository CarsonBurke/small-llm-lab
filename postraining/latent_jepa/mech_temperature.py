"""C2 follow-up: thought content against decoder temperature
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.3 C2). CPU only; reads
the capture's group run and C2's exact candidate probabilities, runs no model.

Per prompt, the group run holds 16 policy draws. Each draw s has its sampled
thoughts and its sampled answer (``answer``), and the same thoughts again with
the answer decoded at the mean: argmax at every step (``mean_answer``, the
deterministic decoder's answer under draw s's thoughts). C2 gives the exact
p_s = P(answer = target | thoughts_s) under the categorical decoder.

- **Thought content** is what changes between draws with the decoder fixed:
  the argmax answers' spread over draws (distinct answers, their entropy, the
  share equal to the deterministic run's answer), and the between-draw
  variance of the expected reward, Var_s p_s.
- **Decoder temperature** is what varies with the thoughts fixed: the share of
  draws whose sampled answer differs from its own argmax answer, and the
  within-draw reward variance, mean_s p_s (1 - p_s).

The reward variance over draws splits exactly (law of total variance) as
Var(r) = mean_s p_s (1 - p_s) + Var_s p_s; ``content_share`` is the second
term's share.

Outputs (``--out-dir`` must not exist): ``prompts.parquet`` (one row per
checkpoint and prompt), ``summary.json`` (per checkpoint and module, bootstrap
CIs over prompts) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "latent_jepa_mech_temperature/v1"
BOOTSTRAP = 2000


def answer_entropy(answers: list) -> float:
    counts = np.array(list(Counter(answers).values()), dtype=np.float64)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def prompt_row(draws: pd.DataFrame, target_probs: np.ndarray, det_answer) -> dict:
    """draws: one prompt's group rows in draw order; target_probs: (S,) exact p_s."""
    if len(draws) != len(target_probs):
        raise ValueError("one exact target probability per draw")
    argmax = draws.mean_answer.tolist()
    within = float((target_probs * (1 - target_probs)).mean())
    between = float(target_probs.var())
    return {
        "draws": len(draws),
        "argmax_distinct": len(set(argmax)), "argmax_entropy": answer_entropy(argmax),
        "argmax_equals_det": float(np.mean([a == det_answer for a in argmax])),
        "argmax_reward": float(draws.mean_reward.mean()), "sampled_reward": float(draws.reward.mean()),
        "sampled_distinct": len(set(draws.answer.tolist())), "sampled_entropy": answer_entropy(draws.answer.tolist()),
        "sampled_differs_from_own_argmax": float((draws.answer.to_numpy() != draws.mean_answer.to_numpy()).mean()),
        "expected_reward": float(target_probs.mean()),
        "var_within": within, "var_between": between,
        "content_share": between / (within + between) if within + between > 0 else float("nan"),
    }


def bootstrap_mean(x: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(x), (BOOTSTRAP, len(x)))
    return [float(v) for v in np.nanpercentile(np.nanmean(x[idx], 1), [2.5, 97.5])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--superposition", type=Path, required=True, help="C2's run (its candidates.parquet)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sup_manifest = json.loads((args.superposition / "manifest.json").read_text())
    cap_sha = hashlib.sha256((args.capture / "manifest.json").read_bytes()).hexdigest()
    if sup_manifest["capture_manifest_sha256"] != cap_sha:
        raise SystemExit("the C2 run did not read this capture")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    cands = pd.read_parquet(args.superposition / "candidates.parquet")
    targets = cands[cands.role == "target"].set_index(["checkpoint", "prompt"]).draw_probs
    rows = []
    for label in sup_manifest["labels"]:
        g = pd.read_parquet(args.capture / label / "group.parquet")
        det = pd.read_parquet(args.capture / label / "det.parquet")
        for pi, draws in g.groupby("prompt", sort=True):
            draws = draws.sort_values("draw")
            p = np.asarray(targets.loc[(label, int(pi))], dtype=np.float64)
            rows.append({"checkpoint": label, "prompt": int(pi), "module": prompts.module[pi],
                         **prompt_row(draws, p, det.answer[pi])})
    frame = pd.DataFrame(rows)
    frame.to_parquet(args.out_dir / "prompts.parquet")
    rng = np.random.default_rng(args.seed)
    keys = [c for c in frame.columns if c not in ("checkpoint", "prompt", "module", "draws")]
    summary = {}
    for (label, module), h in frame.groupby(["checkpoint", "module"], sort=True):
        summary.setdefault(label, {})[module] = {
            "prompts": len(h), **{k: {"mean": float(np.nanmean(h[k])), "ci95": bootstrap_mean(h[k].to_numpy(), rng)}
                                  for k in keys},
            # pooled over prompts: the content share of the module's total within-prompt reward variance
            "content_share_pooled": float(h.var_between.sum() / max((h.var_between + h.var_within).sum(), 1e-300))}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "capture": str(args.capture), "capture_manifest_sha256": cap_sha,
        "superposition": str(args.superposition),
        "superposition_manifest_sha256": hashlib.sha256((args.superposition / "manifest.json").read_bytes()).hexdigest(),
        "candidates_sha256": hashlib.sha256((args.superposition / "candidates.parquet").read_bytes()).hexdigest(),
        "seed": args.seed, "bootstrap": BOOTSTRAP}, indent=2))


if __name__ == "__main__":
    main()
