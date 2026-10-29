"""Continuous-thought evaluation: finished token checkpoints (carry, pause
slots, none) decided greedily on one fixed DeepMind dev panel, at several
thinking-slot counts, and for carry models under the carry ablations.

The panel is the per-module sample of the dev prompts that fit the window
at the largest slot count evaluated, so every checkpoint and every slot
count answers the same prompts. Per prompt and configuration the outcome is
written to ``outcomes_<label>_k<K>[_<ablation>].jsonl`` (paired comparisons:
``scripts/analyze_latent_jepa_thought.py``); each configuration's accuracy,
overall and per module, goes to ``metrics.jsonl`` and to
``tensorboard/<label>[_<ablation>]/`` under main's tags (``bench/``,
``source/<module>/``) against the slot count, so the dashboard overlays the
checkpoints.

What the measurements separate:
- carry against pause at the trained K: serial latent computation against the
  same positions without it (equal inference compute);
- carry at K against carry at other K: whether accuracy follows the chain's
  length (in distribution for every K up to the trained one under mixed
  slot sampling);
- the carry ablations (``token_episode_rollout``): ``zero`` (no state),
  ``mean`` (the panel's mean chain state, the chain's prompt-independent
  content) and ``foreign`` (another prompt's clean chain state at the same
  slot): whether the chain carries content about this problem.

A carry model's chain is also summarized per configuration (``chain/``): the
cosine between successive slot readings (near 1 everywhere is a chain at a
fixed point, adding no serial computation) and the carried input's norm
against the slot embedding's (how loudly the thought speaks).

Rollouts run under bf16 autocast, the training precision.

    python -m postraining.latent_jepa.thought_eval --run-dir postraining/runs/<name> \\
        --checkpoint carry=.../final.pt --checkpoint pause=.../final.pt --slots 0 2 4 8 16
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from .env import load_pretrained
from .runs import Run
from .text import CARRY_ABLATIONS, PANEL_SLOTS, token_episode_rollout

SCHEMA = "token_thought_eval/v2"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path of a token pretraining final.pt")
    ap.add_argument("--slots", type=int, nargs="+", required=True)
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--panel-seed", type=int, default=0)
    ap.add_argument("--max-answer", type=int, default=32)
    args = ap.parse_args(argv)
    labels = [c.split("=", 1)[0] for c in args.checkpoint]
    if any("=" not in c for c in args.checkpoint) or len(set(labels)) != len(labels):
        ap.error("--checkpoint takes distinct label=path pairs")
    if sorted(set(args.slots)) != args.slots or args.slots[0] < 0:
        ap.error("--slots must be increasing and non-negative")
    return args


@torch.no_grad()
def chain_tags(lm, thoughts: torch.Tensor) -> dict[str, float]:
    """``chain/`` summaries of a clean (B, K, dim) chain: per slot k, the
    mean cosine between its reading and the previous slot's (k >= 1), and
    the mean norm of its carried input C h over the slot embedding's."""
    carried = lm.carry(thoughts).norm(dim=-1)
    ratio = (carried / lm.embed.weight[lm.slot_id].float().norm()).mean(0)
    cosine = F.cosine_similarity(thoughts[:, 1:], thoughts[:, :-1], dim=-1).mean(0)
    tags = {f"chain/carried_over_slot_norm_k{k}": float(v) for k, v in enumerate(ratio)}
    tags |= {f"chain/successive_cosine_k{k + 1}": float(v) for k, v in enumerate(cosine)}
    return tags


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the evaluation runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    checkpoints = {label: Path(path) for label, path in (c.split("=", 1) for c in args.checkpoint)}
    loaded = {label: load_pretrained(path, device, arm="token") for label, path in checkpoints.items()}
    corpora = {label: p.contract["data"] for label, p in loaded.items()}
    def same(c):  # the corpus and mixture, whatever the slots and the draw order
        return {k: v for k, v in c.items() if k not in ("slots", "slot_sampling", "seed")}

    reference = next(iter(corpora.values()))
    if any(same(c) != same(reference) for c in corpora.values()):
        raise SystemExit("the checkpoints were trained on different corpora")
    if max(args.slots) > PANEL_SLOTS:
        raise SystemExit(f"the panel holds episodes that fit at {PANEL_SLOTS} slots at most")
    corpus = next(iter(loaded.values())).env.corpus
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, max(args.slots)).panel(
        args.per_module, args.panel_seed)
    contract = {"stage": "thought_eval", "schema": SCHEMA, "slots": args.slots, "per_module": args.per_module,
                "panel_seed": args.panel_seed, "max_answer": args.max_answer, "panel_prompts": len(episodes),
                "precision": "bf16 autocast",
                "checkpoints": {label: {"path": str(path.resolve()), "sha256": loaded[label].digest,
                                        "token": loaded[label].contract["token"],
                                        "trained_slots": corpora[label]["slots"],
                                        "slot_sampling": corpora[label].get("slot_sampling", "fixed"),
                                        "parent": loaded[label].contract.get("parent")}
                                for label, path in checkpoints.items()}}
    run = Run(args.run_dir, contract)
    modules = np.array(episodes.modules)
    summary, writers = {}, {}
    for label, pre in loaded.items():
        lm = pre.model.eval().requires_grad_(False)
        for k in args.slots:
            for ablation in CARRY_ABLATIONS if lm.carries and k > 0 else ("none",):
                start = time.perf_counter()
                with torch.autocast("cuda", torch.bfloat16):
                    ro = token_episode_rollout(lm, episodes, slots=k, max_answer=args.max_answer,
                                               carry_ablation=ablation)
                rewards = ro.rewards.float().cpu().numpy()
                name = f"{label}_k{k}" + ("" if ablation == "none" else f"_{ablation}")
                with open(run.dir / f"outcomes_{name}.jsonl", "w") as f:
                    for i in range(len(episodes)):
                        f.write(json.dumps({"module": episodes.modules[i], "question": episodes.questions[i],
                                            "target": episodes.answers[i], "answer": ro.answers[i],
                                            "reward": float(rewards[i])}) + "\n")
                tags = {"bench/deterministic_accuracy": float(rewards.mean()),
                        "bench/answer_format_fraction": sum(a is not None for a in ro.answers) / len(ro.answers),
                        "bench/deterministic_actions_per_trajectory": float(ro.valid.sum(1).float().mean()),
                        "perf/bench_eval_seconds": time.perf_counter() - start}
                tags |= {f"source/{m}/exact_accuracy": float(rewards[modules == m].mean()) for m in sorted(set(modules))}
                if ro.thoughts is not None and ablation == "none":
                    tags |= chain_tags(lm, ro.thoughts.float())
                run.scalars(k, tags, name)
                series = label + ("" if ablation == "none" else f"_{ablation}")
                if series not in writers:
                    writers[series] = SummaryWriter(str(run.tensorboard / series))
                for tag, value in tags.items():
                    writers[series].add_scalar(tag, value, k)
                summary[name] = tags["bench/deterministic_accuracy"]
                print(f"{name}: {summary[name]:.4f}", flush=True)
    for writer in writers.values():
        writer.close()
    (run.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    run.close()


if __name__ == "__main__":
    main()
