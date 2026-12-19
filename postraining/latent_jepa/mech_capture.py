"""State capture for the thought-mechanism study
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.1).

The same dev prompts go through each checkpoint:

- the bench panel (every gradable dev module x 256, built as ``rl.decide``'s
  bench builds it), then ``--extra`` more prompts per focus module
  (``mech_variables.FOCUS_MODULES``). The extras are the next prompts of the
  same per-module permutation, so the bench panel is the prefix;
- the deterministic run. The bench panel runs in one batch, as the bench
  does, and is checked answer for answer against ``--reference`` (the run's
  ``outcomes_dev_iter{N}.jsonl``). A horizon run then gives the mean answer
  latents mu_j for every answer step. The latents never depend on a decoded
  token, so this run decodes the same answer (agreement is recorded), and the
  exact log-probability of any candidate string can be read off it offline,
  with the saved prototypes;
- a traced teacher-forced forward over the horizon run's sequence, at
  ``COLUMNS``. It records the residual stream at the predictor input and
  after each block, plus the final-norm h; the thoughts z, their means and
  sigma(h); attention probabilities per layer and head, summed over
  ``REGIONS`` of keys, plus the full key rows (indexed by sequence position)
  for the first ``--full-attention`` prompts per module. Parity fails
  closed: the traced h and mu must equal ``actor.predict``'s, and the traced
  thought means must equal the rollout's;
- the group run, for the first ``--group-prompts`` bench prompts per focus
  module: ``--group`` policy draws each (thought and answer noise, the
  checkpoint's decoder policy). Then each draw again with its own thoughts
  forced and the answer at the mean (horizon, argmax), which gives that
  draw's thought-conditional answer, its mu_j chain, and the final h and
  layer-2 residual at the slot columns and at ``<answer>``.

Outputs (fp16 arrays, ``--out-dir`` must not exist): ``prompts.parquet``,
``<label>/*.npy``, ``<label>/det.parquet`` and ``<label>/group.parquet``, a
copy of this package's source, and ``manifest.json``. The manifest records
the input hashes, seeds, parity, and every file's sha256.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .critic import sequence
from .env import TextEnv, load_pretrained
from .mech_variables import FOCUS_MODULES
from .model import padded_layout
from .runs import load_parent, sha256_file
from .text import think_columns
from .think_necessity import policy_at

SCHEMA = "latent_jepa_mech_capture/v1"
BENCH_PER_MODULE = 256
# Seed domains apart from rl.py's (bench 1 << 62, decode 1 << 61) and from each other.
GROUP_SEED_DOMAIN = 5 << 59
GROUP_DECODE_OFFSET = 1 << 40
ANSWER_COLUMNS = 8
# Captured columns relative to the prompt width P (prompts right-aligned, ending
# ``<think> <slot>*K </think> <answer>``), then the answer latents P + j.
LAYER_NAMES = ("input", "block1", "block2", "block3", "block4", "h")
# Layers whose state at a slot writes no K/V (the last block's output and h
# feed only the final norm and mu): they act only through the next thought,
# so at the last slot they act on nothing.
RECURRENCE_ONLY = ("block4", "h")
REGIONS = ("eot", "question", "think", *(f"slot{s}" for s in range(8)), "end_think", "answer_token", "answer_latents")
GROUP_LAYERS = (2, 5)  # block2 residual and the final h, for the group run's states


def column_names(slots: int, answers: int = ANSWER_COLUMNS) -> list[str]:
    return ["q_last", "think", *(f"slot{s}" for s in range(slots)), "end_think", "answer_token",
            *(f"ans{j}" for j in range(answers))]


def column_index(width: int, slots: int, answers: int = ANSWER_COLUMNS) -> np.ndarray:
    """The captured columns of a [prompt, completion][:, :-1] sequence whose
    prompt part is ``width`` wide."""
    cols = think_columns(width, slots)
    return np.array([cols.start - 2, cols.start - 1, *range(cols.start, cols.stop), width - 2, width - 1,
                     *range(width, width + answers)])


def key_regions(prompt_lengths: np.ndarray, width: int, total: int, slots: int) -> np.ndarray:
    """(rows, total) region id of every key column, ``len(REGIONS)`` for padding."""
    if slots != 8:
        raise ValueError("REGIONS name eight slots")
    out = np.full((len(prompt_lengths), total), len(REGIONS), dtype=np.int64)
    cols = think_columns(width, slots)
    for i, n in enumerate(prompt_lengths):
        start = width - int(n)
        out[i, start] = 0
        out[i, start + 1:cols.start - 1] = 1
    out[:, cols.start - 1] = 2
    out[:, cols.start:cols.stop] = 3 + np.arange(slots)
    out[:, width - 2] = 3 + slots
    out[:, width - 1] = 4 + slots
    out[:, width:] = 5 + slots
    return out


def bench_and_extra(panel_modules: list[str], extra: int, focus: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Indices into a per-module panel (sorted by module, draw order within)
    of the bench prefix (BENCH_PER_MODULE per module) and of the extras (the
    next ``extra`` of each focus module)."""
    modules = np.asarray(panel_modules)
    bench, more = [], []
    for m in sorted(set(panel_modules)):
        rows = np.flatnonzero(modules == m)
        if len(rows) < BENCH_PER_MODULE + (extra if m in focus else 0):
            raise SystemExit(f"{m}: {len(rows)} dev prompts, fewer than the capture needs")
        bench += rows[:BENCH_PER_MODULE].tolist()
        if m in focus:
            more += rows[BENCH_PER_MODULE:BENCH_PER_MODULE + extra].tolist()
    return np.asarray(bench), np.asarray(more)


@torch.no_grad()
def traced_forward(actor, latents, positions, mask, query_cols, regions, full: torch.Tensor | None):
    """``actor.predict`` over (B, T, k) with the per-block residuals and the
    attention of ``query_cols`` (Q,) recorded. Each block computes exactly as
    ``model.Block`` does (SDPA with the same mask), and the probabilities are
    a separate softmax of the same scores.

    Returns the residuals (B, Q, layers + 2, D) at ``query_cols``, h and mu
    over all columns, the region-summed attention (B, layers, heads, Q, R),
    and the full attention rows (B, layers, heads, Q, T) for the rows in
    ``full``."""
    pred = actor.predictor
    x = actor.predictor_in(latents) + pred.pos[positions]
    q_idx = torch.as_tensor(query_cols, device=latents.device)
    resid = [x[:, q_idx]]
    agg, rows = [], []
    nreg = len(REGIONS) + 1
    for block in pred.blocks:
        b, t, d = x.shape
        q, k, v = block.qkv(block.norm1(x)).view(b, t, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        scores = (q[:, :, q_idx] @ k.transpose(-1, -2)) * (d // block.heads) ** -0.5
        probs = scores.masked_fill(~mask[:, :, q_idx], float("-inf")).softmax(-1)  # (B, H, Q, T)
        index = regions[:, None, None, :].expand_as(probs)
        agg.append(torch.zeros(*probs.shape[:3], nreg, device=x.device).scatter_add_(-1, index, probs)[..., :-1])
        if full is not None:
            rows.append(probs[full])
        x = x + block.proj(out.transpose(1, 2).reshape(b, t, d))
        x = x + block.mlp(block.norm2(x))
        resid.append(x[:, q_idx])
    h = pred.norm(x)
    resid.append(h[:, q_idx])
    mu = actor.mu_proj(h, None, False)
    return (torch.stack(resid, 2), h, mu, torch.stack(agg, 1),
            torch.stack(rows, 1) if full is not None else None)


def horizons(env: TextEnv, episodes, max_len: int, device) -> torch.Tensor:
    """Each row's full answer room (the most answer slots its window holds,
    within max_answer): the horizon run records mu_j at every step."""
    lengths = torch.as_tensor([len(episodes.prompt(i, env.slots)) for i in range(len(episodes))], device=device)
    room = (max_len - lengths).clamp(max=env.max_answer)  # positions last + 1 .. max_len - 1
    return room


class Store:
    """Per-checkpoint arrays accumulated chunk by chunk, saved as .npy."""

    def __init__(self, root: Path):
        self.root, self.parts = root, {}
        root.mkdir(parents=True)

    def add(self, name: str, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        self.parts.setdefault(name, []).append(x)

    def save(self) -> dict:
        files = {}
        for name, parts in self.parts.items():
            arr = np.concatenate(parts)
            path = self.root / f"{name}.npy"
            np.save(path, arr)
            files[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        return files


def capture_rows(actor, std_head, ro, slots: int, store: Store, prefix: str, full_mask: np.ndarray | None,
                 layers: tuple[int, ...] | None = None, chunk: int = 256) -> dict:
    """The traced forward over a horizon rollout ``ro`` in row chunks, into
    ``store`` (names under ``prefix``). Returns the parity errors."""
    if len(actor.predictor.blocks) + 2 != len(LAYER_NAMES):
        raise SystemExit(f"LAYER_NAMES name a {len(LAYER_NAMES) - 2}-block predictor")
    width = ro.prompt_latents.shape[1]
    z, key_valid, _ = sequence(ro.prompt_latents, ro.prompt_valid, ro.latents, ro.valid)
    key_valid = key_valid[:, :-1]
    z = z[:, :-1]
    total = z.shape[1]
    query = column_index(width, slots)
    if query[-1] >= total:
        raise SystemExit(f"the run holds {total - width} answer columns, fewer than {ANSWER_COLUMNS}")
    lengths = ro.prompt_valid.sum(1).cpu().numpy()
    regions = torch.as_tensor(key_regions(lengths, width, total, slots), device=z.device)
    cols = think_columns(width, slots)
    producing = torch.arange(cols.start - 1, cols.stop - 1, device=z.device)
    err = {"h_vs_predict": 0.0, "mu_vs_predict": 0.0, "think_means_vs_rollout": 0.0, "answer_means_vs_rollout": 0.0}
    for s in range(0, len(z), chunk):
        sl = slice(s, s + chunk)
        full = None if full_mask is None else torch.as_tensor(full_mask[sl], device=z.device)
        positions, mask = padded_layout(key_valid[sl], actor.cfg.max_len)  # per chunk: the mask is rows x T x T
        resid, h, mu, agg, rows = traced_forward(actor, z[sl], positions, mask, query,
                                                 regions[sl], full)
        ref_mu, ref_h = actor.predict(z[sl], positions=positions, mask=mask, track=False)
        err["h_vs_predict"] = max(err["h_vs_predict"], float((h - ref_h).abs().max()))
        err["mu_vs_predict"] = max(err["mu_vs_predict"], float((mu.float() - ref_mu.float()).abs().max()))
        err["think_means_vs_rollout"] = max(err["think_means_vs_rollout"], float(
            (mu[:, producing].float() - ro.think_means[sl]).abs().max()))
        answer_mu = mu[:, width - 1:].float()
        answer_valid = ro.valid[sl, :answer_mu.shape[1]]
        err["answer_means_vs_rollout"] = max(err["answer_means_vs_rollout"], float(
            ((answer_mu - ro.means[sl, :answer_mu.shape[1]]).abs().amax(-1) * answer_valid).max()))
        sigma = std_head(h[:, producing])
        if layers is not None:  # the slot columns and <answer> (``group_columns``)
            resid = resid[:, [*range(2, 2 + slots), 3 + slots]][:, :, list(layers)]
        store.add(f"{prefix}resid", resid.half())
        store.add(f"{prefix}thought_sigma", sigma.half())
        if layers is None:
            store.add(f"{prefix}attn_regions", agg.half())
            if rows is not None and len(rows):
                # Key columns -> sequence positions (rows are left-padded; padding has probability 0).
                place = torch.zeros(*rows.shape[:-1], actor.cfg.max_len, device=z.device)
                pos = positions[full][:, None, None, None, :].expand_as(rows)
                store.add(f"{prefix}attn_full", place.scatter_add_(-1, pos, rows).half())
    return err


def group_columns(slots: int) -> list[str]:
    return [*(f"slot{s}" for s in range(slots)), "answer_token"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="label=path of a latent RL checkpoint, or label=parent")
    ap.add_argument("--reference", action="append", default=[],
                    help="label=path of that checkpoint's outcomes_dev_iter{N}.jsonl (the bench panel's det run)")
    ap.add_argument("--think-slots", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--extra", type=int, default=256, help="prompts per focus module beyond the bench panel")
    ap.add_argument("--full-attention", type=int, default=128, help="bench prompts per module with full attention")
    ap.add_argument("--group-prompts", type=int, default=128, help="bench prompts per focus module drawn as groups")
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--group-chunk", type=int, default=64, help="prompts per group-run forward")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    checkpoints = [tuple(c.split("=", 1)) for c in args.checkpoint]
    references = dict(tuple(c.split("=", 1)) for c in args.reference)
    if any(len(c) != 2 for c in checkpoints) or len({c[0] for c in checkpoints}) != len(checkpoints):
        ap.error("--checkpoint takes distinct label=path pairs")
    if not set(references) <= {c[0] for c in checkpoints}:
        ap.error("--reference labels name checkpoints")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # rl.py's actor precision: the bench's own outcomes
    torch.backends.cudnn.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).parent, args.out_dir / "source" / "latent_jepa",
                    ignore=shutil.ignore_patterns("__pycache__"))
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    slots = args.think_slots
    env = TextEnv(corpus, pre.env.max_answer, think=slots)
    panel = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, env.slots).panel(BENCH_PER_MODULE + args.extra, 0)
    if missing := set(FOCUS_MODULES) - set(panel.modules):
        raise SystemExit(f"focus modules missing from the dev panel: {sorted(missing)}")
    if not 0 < args.group_prompts <= BENCH_PER_MODULE or args.full_attention > BENCH_PER_MODULE:
        raise SystemExit("--group-prompts and --full-attention select bench prompts (1..256 per module)")
    bench_idx, extra_idx = bench_and_extra(panel.modules, args.extra, FOCUS_MODULES)
    bench, extra = panel.select(bench_idx), panel.select(extra_idx)
    check = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, env.slots).panel(BENCH_PER_MODULE, 0)
    if bench.questions != check.questions:
        raise SystemExit("the bench prefix is not the bench panel")
    episodes = [bench, extra]
    modules = bench.modules + extra.modules
    rank = np.concatenate([np.arange(len(bench)) - np.searchsorted(np.asarray(bench.modules), bench.modules),
                           BENCH_PER_MODULE + np.arange(len(extra)) - np.searchsorted(np.asarray(extra.modules),
                                                                                      extra.modules)])
    full_mask = rank < args.full_attention
    in_group = np.array([i < len(bench) and m in FOCUS_MODULES and r < args.group_prompts
                         for i, (m, r) in enumerate(zip(modules, rank))])
    prompts = pd.DataFrame({"module": modules, "question": bench.questions + extra.questions,
                            "target": bench.answers + extra.answers, "module_rank": rank,
                            "bench_panel": np.arange(len(modules)) < len(bench), "full_attention": full_mask,
                            "group": in_group})
    prompts.to_parquet(args.out_dir / "prompts.parquet")

    manifest = {"schema": SCHEMA, "argv": sys.argv, "pretrain": {"path": str(args.pretrain), "sha256": pre.digest},
                "corpus": corpus.contract(), "columns": column_names(slots), "layers": list(LAYER_NAMES),
                "regions": list(REGIONS), "group_columns": group_columns(slots),
                "column_validity": "column ans{j} is the state that consumed answer latent j: real only where "
                                   "answer_valid[:, j] (a row's horizon can end before ANSWER_COLUMNS)",
                "group_layers": [LAYER_NAMES[i] for i in GROUP_LAYERS],
                "seeds": {"group_domain": GROUP_SEED_DOMAIN, "group_decode_offset": GROUP_DECODE_OFFSET,
                          "seed": args.seed},
                "counts": {"prompts": len(modules), "bench": len(bench), "extra": len(extra),
                           "full_attention": int(full_mask.sum()), "group_prompts": int(in_group.sum()),
                           "group": args.group},
                "checkpoints": {}}
    for label, path in checkpoints:
        if path != "parent":
            load_parent(Path(path))  # the .sha256 sidecar must match
        actor, std, decoder, ck_slots, decode_sample, iteration, digest = policy_at(pre, label, path, args, device)
        if ck_slots != slots:
            raise SystemExit(f"{label}: {ck_slots} thinking slots, not {slots}")
        store = Store(args.out_dir / label)
        report = {"path": path, "sha256": digest, "iteration": iteration, "decode_sample": decode_sample}
        det_rows, parity = [], {}
        for name, eps in zip(("bench", "extra"), episodes):
            det = env.rollout(actor, decoder, eps)
            hor = env.rollout(actor, decoder, eps, horizon=horizons(env, eps, actor.cfg.max_len, device))
            agree = [a == b for a, b in zip(det.answers, hor.answers)]
            parity[f"{name}_horizon_answer_agreement"] = float(np.mean(agree))
            if not all(agree):  # the same mu chain decodes the same answer, or the mu_j premise is broken
                raise SystemExit(f"{label} {name}: the horizon run decodes {len(agree) - sum(agree)} answers "
                                 "differently from the deterministic run")
            rewards = det.rewards.cpu().tolist()
            det_rows += [{"answer": a, "reward": r, "horizon_answer": b}
                         for a, r, b in zip(det.answers, rewards, hor.answers)]
            if name == "bench" and label in references:
                with open(references[label]) as f:
                    ref = [json.loads(line) for line in f]
                same = len(ref) == len(eps) and all(
                    x["question"] == q and x["answer"] == a and x["reward"] == r
                    for x, q, a, r in zip(ref, eps.questions, det.answers, rewards))
                if not same:
                    raise SystemExit(f"{label}: the deterministic run does not reproduce {references[label]}")
                report["reference"] = {"path": references[label], "sha256": sha256_file(Path(references[label])),
                                       "reproduced": True}
            offset = 0 if name == "bench" else len(bench)
            err = capture_rows(actor, std, hor, slots, store, "", full_mask[offset:offset + len(eps)])
            parity[name] = err
            store.add("thoughts", hor.prompt_latents[:, think_columns(hor.prompt_latents.shape[1], slots)].half())
            store.add("thought_means", hor.think_means.half())
            store.add("answer_means", F.pad(hor.means, (0, 0, 0, env.max_answer - hor.means.shape[1])).half())
            store.add("answer_valid", F.pad(hor.valid.to(torch.uint8), (0, env.max_answer - hor.valid.shape[1])))
        np.save(args.out_dir / label / "prototypes.npy", decoder.prototypes.detach().float().cpu().numpy())
        pd.DataFrame(det_rows).to_parquet(args.out_dir / label / "det.parquet")

        # The group run: policy draws, then each draw's thoughts with the answer at the mean.
        group_idx = np.flatnonzero(in_group)
        if group_idx.max() >= len(bench):
            raise SystemExit("group prompts come from the bench panel")
        group_rows = []
        for c, start in enumerate(range(0, len(group_idx), args.group_chunk)):
            idx = group_idx[start:start + args.group_chunk]
            part = bench.select(idx)
            gen = torch.Generator(device=device).manual_seed(GROUP_SEED_DOMAIN + (args.seed << 32) + c)
            tokens = torch.Generator(device=device).manual_seed(
                GROUP_SEED_DOMAIN + GROUP_DECODE_OFFSET + (args.seed << 32) + c) if decode_sample else None
            ro = env.rollout(actor, decoder, part, std=std, generator=gen, group=args.group, decode_generator=tokens)
            drawn = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], slots)]
            reps = part.select(np.repeat(np.arange(len(idx)), args.group))
            every = torch.ones(slots, dtype=torch.bool, device=device)
            mean = env.rollout(actor, decoder, reps, think_forced=drawn, think_override=every,
                               horizon=horizons(env, reps, actor.cfg.max_len, device))
            if not torch.equal(mean.prompt_latents[:, think_columns(mean.prompt_latents.shape[1], slots)], drawn):
                raise SystemExit("the forced thoughts were not fed")
            err = capture_rows(actor, std, mean, slots, store, "group_", None, GROUP_LAYERS)
            for key, v in err.items():
                parity.setdefault("group", {})[key] = max(parity.get("group", {}).get(key, 0.0), v)
            store.add("group_thoughts", drawn.half())
            store.add("group_thought_means", ro.think_means.half())
            store.add("group_answer_means", F.pad(mean.means, (0, 0, 0, env.max_answer - mean.means.shape[1])).half())
            store.add("group_answer_valid", F.pad(mean.valid.to(torch.uint8), (0, env.max_answer - mean.valid.shape[1])))
            rewards, mean_rewards = ro.rewards.cpu().tolist(), mean.rewards.cpu().tolist()
            group_rows += [{"prompt": int(idx[i // args.group]), "draw": i % args.group, "answer": ro.answers[i],
                            "reward": rewards[i], "mean_answer": mean.answers[i], "mean_reward": mean_rewards[i]}
                           for i in range(len(ro.answers))]
        pd.DataFrame(group_rows).to_parquet(args.out_dir / label / "group.parquet")
        report["files"] = store.save()
        for key in ("h_vs_predict", "mu_vs_predict"):
            worst = max(p[key] for p in (parity["bench"], parity["extra"], parity["group"]))
            if worst > 1e-4:
                raise SystemExit(f"{label}: traced forward {key} differs by {worst:.3g}")
        for key in ("think_means_vs_rollout", "answer_means_vs_rollout"):
            worst = max(parity[n][key] for n in ("bench", "extra", "group"))
            if worst > 1e-3:
                raise SystemExit(f"{label}: teacher-forced {key} differs by {worst:.3g}")
        report["parity"] = parity
        manifest["checkpoints"][label] = report
        print(f"{label}: iter {iteration} det acc {np.mean([r['reward'] for r in det_rows]):.4f} parity "
              f"{json.dumps(parity)}", flush=True)
        del actor, std, decoder, store, det, hor, ro, mean
        torch.cuda.empty_cache()
    manifest["sha256"] = {str(p.relative_to(args.out_dir)): sha256_file(p)
                          for p in sorted(args.out_dir.rglob("*")) if p.is_file()}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
