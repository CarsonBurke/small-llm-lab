"""C2, superposition against separate sampled trajectories, from the capture's
group run (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.3 C2).
CPU analysis of captured arrays; no model runs here.

The capture's group run holds, per focus prompt, 16 policy draws of the
thoughts, then each draw again with its own thoughts forced and the answer
latents at the mean: the mu_j chain that draw's thoughts produce. The latents
never depend on a decoded token, so with the saved prototypes the exact
probability that the policy's categorical decoder writes candidate c given
draw s's thoughts is ``marginal.expected_exact_match`` over c's byte lattice
(every tokenization of c, then ``</answer>``):

  p_s(c) = P(answer = c | thoughts_s), with "other" = 1 - sum_c p_s(c).

Candidates come from ``mech_variables`` (the target, frontier intermediates,
distractors and echoes, deduplicated). Per prompt, with p_s over C plus
"other":

  H(mean_s p_s) = mean_s H(p_s) + I(s; c).

- High mean_s H(p_s), its mass spread over valid candidates within each
  draw: several candidates coexist in one thought state (superposition).
- Low per-draw entropy with a high I(s; c): separate sampled trajectories,
  each committed to one candidate.
- The null for I: each draw's probabilities permuted over the candidate
  labels independently (``SHUFFLES`` times), which keeps every draw's entropy
  and destroys agreement between draws.

The deterministic run (thoughts at the mean) is scored the same way: the
mean-thought state's own candidate distribution and its target rank.

Outputs (``--out-dir`` must not exist): ``prompts.parquet`` (one row per
checkpoint and prompt), ``candidates.parquet`` (one row per checkpoint,
prompt and candidate: the per-draw and deterministic probabilities),
``summary.json`` (per checkpoint and module, with bootstrap CIs over
prompts) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import mech_variables as MV
from . import vocab as V
from .marginal import LatticeBuilder, expected_exact_match

SCHEMA = "latent_jepa_mech_superposition/v1"
SHUFFLES = 200
BOOTSTRAP = 2000
EPS = 1e-300


def candidate_set(p: MV.Problem) -> tuple[list[str], list[str]]:
    """(candidates, their roles), the target first; a string keeps its first role."""
    out, roles = [], []
    for role in ("target", *[r for r in p.candidates if r != "target"]):
        for c in p.candidates.get(role, []):
            if c not in out:
                out.append(c)
                roles.append(role)
    return out, roles


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, None))).sum(axis)


def decomposition(p: np.ndarray) -> dict:
    """p (S, C+1): per-draw distributions over the candidates and "other"."""
    mixed = p.mean(0)
    h_mixed, h_draw = float(entropy(mixed)), float(entropy(p).mean())
    return {"h_mixed": h_mixed, "h_draw": h_draw, "mutual_information": h_mixed - h_draw}


def shuffled_information(p: np.ndarray, rng: np.random.Generator, shuffles: int = SHUFFLES) -> float:
    """Mean I(s; c) with each draw's probabilities permuted over the labels."""
    s, c = p.shape
    out = np.empty(shuffles)
    for t in range(shuffles):
        perm = np.argsort(rng.random((s, c)), 1)
        q = np.take_along_axis(p, perm, 1)
        out[t] = entropy(q.mean(0)) - entropy(q).mean()
    return float(out.mean())


def log_softmax_logits(means: np.ndarray, prototypes: torch.Tensor) -> torch.Tensor:
    """The prototype decoder's log softmax (``model.PrototypeDecoder``) at (R, A, k) latents."""
    z = torch.as_tensor(np.asarray(means, dtype=np.float32))
    logits = z @ prototypes.T - 0.5 * prototypes.square().sum(-1)
    return torch.log_softmax(logits.double(), -1)


def candidate_probs(means: np.ndarray, valid: np.ndarray, cands: list[str], prototypes: torch.Tensor,
                    lattices: LatticeBuilder) -> np.ndarray:
    """(R, C) exact P(answer = c | latents) for every row and candidate."""
    logp = log_softmax_logits(means, prototypes)
    ok = torch.as_tensor(np.asarray(valid, dtype=bool))
    rows = logp.shape[0]
    out = np.zeros((rows, len(cands)))
    lat = lattices(cands * rows, "cpu")
    rep = logp.repeat_interleave(len(cands), 0)
    out[:] = expected_exact_match(rep, ok.repeat_interleave(len(cands), 0), lat).view(rows, len(cands)).numpy()
    return out


def bootstrap_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), (BOOTSTRAP, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.capture / "manifest.json").read_text())
    corpus = manifest["corpus"]
    vocab = V.from_contract(corpus["vocab"], Path(corpus["root"]))
    lattices = LatticeBuilder(vocab)
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    group = manifest["counts"]["group"]
    labels = args.labels or list(manifest["checkpoints"])
    prompt_rows, cand_rows = [], []
    for label in labels:
        store = args.capture / label
        prototypes = torch.as_tensor(np.load(store / "prototypes.npy"))
        g = pd.read_parquet(store / "group.parquet")
        g_means = np.load(store / "group_answer_means.npy", mmap_mode="r")
        g_valid = np.load(store / "group_answer_valid.npy", mmap_mode="r")
        d_means = np.load(store / "answer_means.npy", mmap_mode="r")
        d_valid = np.load(store / "answer_valid.npy", mmap_mode="r")
        det = pd.read_parquet(store / "det.parquet")
        order = g.prompt.to_numpy()
        if len(order) % group or not (order.reshape(-1, group) == order.reshape(-1, group)[:, :1]).all():
            raise SystemExit(f"{label}: group rows are not prompt-major")
        rng = np.random.default_rng(args.seed)
        for b, pi in enumerate(order[::group]):
            module, question = prompts.module[pi], prompts.question[pi]
            prob = MV.parse(module, question)
            if prob.answer != prompts.target[pi]:
                raise SystemExit(f"{question}: the parse disagrees with the gold answer")
            cands, roles = candidate_set(prob)
            rows = slice(b * group, (b + 1) * group)
            p = candidate_probs(g_means[rows], g_valid[rows].astype(bool), cands, prototypes, lattices)
            pd_det = candidate_probs(d_means[pi:pi + 1], d_valid[pi:pi + 1].astype(bool), cands, prototypes,
                                     lattices)[0]
            if (p.sum(1) > 1 + 1e-9).any():
                raise SystemExit(f"{question}: candidate probabilities exceed 1 (duplicate strings?)")
            full = np.concatenate([p, 1 - p.sum(1, keepdims=True)], 1).clip(0, 1)
            dec = decomposition(full)
            within = p / np.clip(p.sum(1, keepdims=True), EPS, None)  # the candidates only, per draw
            dec_c = decomposition(within)
            sampled = g.iloc[rows]
            prompt_rows.append({
                "checkpoint": label, "prompt": int(pi), "module": module, "question": question,
                "candidates": len(cands), **dec, "mi_shuffle": shuffled_information(full, rng),
                "h_draw_candidates": dec_c["h_draw"], "mi_candidates": dec_c["mutual_information"],
                "mi_candidates_shuffle": shuffled_information(within, rng),
                "candidate_mass": float(p.sum(1).mean()), "target_prob": float(p[:, 0].mean()),
                "draws_argmax_distinct": len(set(p.argmax(1).tolist())),
                "det_target_prob": float(pd_det[0]), "det_candidate_mass": float(pd_det.sum()),
                "det_target_rank": int((pd_det > pd_det[0]).sum()),
                "det_correct": bool(det.reward[pi] == 1), "sampled_reward": float(sampled.reward.mean()),
                "mean_answer_reward": float(sampled.mean_reward.mean())})
            for ci, (c, role) in enumerate(zip(cands, roles)):
                cand_rows.append({"checkpoint": label, "prompt": int(pi), "module": module, "candidate": c,
                                  "role": role, "det_prob": float(pd_det[ci]),
                                  "draw_probs": p[:, ci].astype(np.float32).tolist()})
        print(f"{label}: {len(order) // group} prompts", flush=True)
    pf, cf = pd.DataFrame(prompt_rows), pd.DataFrame(cand_rows)
    pf.to_parquet(args.out_dir / "prompts.parquet")
    cf.to_parquet(args.out_dir / "candidates.parquet")
    summary = {}
    rng = np.random.default_rng(args.seed)
    keys = ("h_mixed", "h_draw", "mutual_information", "mi_shuffle", "h_draw_candidates", "mi_candidates",
            "mi_candidates_shuffle", "candidate_mass", "target_prob", "det_target_prob", "sampled_reward")
    for (label, module), h in pf.groupby(["checkpoint", "module"], sort=True):
        summary.setdefault(label, {})[module] = {
            "prompts": len(h), **{k: {"mean": float(h[k].mean()), "ci95": bootstrap_mean(h[k].to_numpy(), rng)}
                                  for k in keys},
            "mi_over_shuffle": float(h.mutual_information.sum() / max(h.mi_shuffle.sum(), EPS))}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "capture": str(args.capture),
        "capture_manifest_sha256": hashlib.sha256((args.capture / "manifest.json").read_bytes()).hexdigest(),
        "labels": labels, "seed": args.seed, "shuffles": SHUFFLES, "bootstrap": BOOTSTRAP}, indent=2))


if __name__ == "__main__":
    main()
