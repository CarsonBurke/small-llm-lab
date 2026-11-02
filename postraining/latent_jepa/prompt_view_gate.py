"""Does running one policy on answer-preserving rewrites of the prompt give content a vote can use (CUDA; queue through mlq)?

Same weights and no gold: the question as written and textual rewrites of it, each answered once at the means. Plurality
across the views a prompt has, ties to the original, against the original alone. Paired over prompts, one panel draw."""

from __future__ import annotations

import argparse
import json
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .text import Episodes, grade

SCHEMA = "latent_prompt_views/v1"
PREFIXES = ("Calculate", "What is", "Evaluate", "Work out", "Compute", "Determine")
PREFIX = re.compile(rf"^({'|'.join(PREFIXES)})\s+", re.I)
TIGHT = re.compile(r"(?<=[\d\w)])\s*([+*/])\s*(?=[\d(\-\w])")
LOOSE = re.compile(r"(?<=[\d)])([+*/])(?=[\d(\-])")


def views(question: str) -> list[str]:
    """Distinct rewrites of ``question``, itself first. None changes a number, name or operation."""
    out = [question]
    out.append(question[:-1] if question[-1:] in ".?" else question + ("?" if question.lower().startswith("what") else "."))
    out.append(LOOSE.sub(r" \1 ", question))
    out.append(TIGHT.sub(r"\1", question))
    if (m := PREFIX.match(question)):
        rest = question[m.end():]
        for other in PREFIXES:
            if other.lower() != m.group(1).lower():
                body = rest[:-1] if rest[-1:] in ".?" else rest
                out.append(f"{other} {body}{'?' if other == 'What is' else '.'}")
    return list(dict.fromkeys(out))


def drawn_views(episodes: Episodes, salt: int, longest: int) -> Episodes:
    """``episodes`` with each question replaced by one view of it, drawn by question and ``salt``; answers unchanged, and
    no view past ``longest`` characters."""
    picked = []
    for q in episodes.questions:
        options = [v for v in views(q) if len(v) <= longest] or [q]
        picked.append(options[zlib.crc32(f"{salt}:{q}".encode()) % len(options)])
    frame = pd.DataFrame({"question": picked, "answer": episodes.answers, "module": episodes.modules, "gradable": episodes.gradable})
    return Episodes.from_frame(episodes.vocab, frame)


def plurality(answers: list[str | None]) -> str | None:
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    top = max(counts.values())
    return next(a for a in answers if a is not None and counts[a] == top)


def main(argv=None):
    from .env import TextEnv, load_pretrained
    from .think_attribution_probe import paired
    from .think_necessity import policy_at

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True, help="label=path")
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, static_kv=True)
    args.think_slots = 0
    label, path = args.checkpoint.split("=", 1)
    actor, _, decoder, *_, digest = policy_at(pre, label, path, args, device)
    rng = np.random.default_rng(0)
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "sha256": digest, "panels": {}}
    for split in ("dev", "sealed"):
        episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(args.per_module, 0)
        per_prompt = [views(q) for q in episodes.questions]
        flat = [(i, v) for i, vs in enumerate(per_prompt) for v in vs]
        frame = pd.DataFrame({"question": [v for _, v in flat], "answer": [episodes.answers[i] for i, _ in flat],
                              "module": [episodes.modules[i] for i, _ in flat], "gradable": [True] * len(flat)})
        rows = Episodes.from_frame(episodes.vocab, frame)
        order = np.argsort(rows.question_ids.lengths, kind="stable")
        answers: list[str | None] = [None] * len(flat)
        with torch.inference_mode():
            for at in range(0, len(flat), args.chunk):
                part = order[at:at + args.chunk]
                for j, a in zip(part, env.rollout(actor, decoder, rows.select(part)).answers):
                    answers[int(j)] = a
        got: list[list[str | None]] = [[] for _ in per_prompt]
        for (i, _), a in zip(flat, answers):
            got[i].append(a)
        gold = episodes.answers
        base = grade([g[0] for g in got], gold).float().cpu().numpy()
        vote = grade([plurality(g) for g in got], gold).float().cpu().numpy()
        anyone = np.array([float(gold[i] in got[i]) for i in range(len(got))])
        agree = np.array([len({a for a in g}) == 1 for g in got])
        wrong = base < .5
        rescue = [float(gold[i] in got[i][1:]) for i in np.flatnonzero(wrong)]
        multi = np.array([len(g) > 1 for g in got])
        out = {"prompts": len(got), "mean_views": float(np.mean([len(g) for g in got])), "with_views": float(multi.mean()), "original": float(base.mean()), "vote": float(vote.mean()),
               "vote_minus_original": paired(vote, base, rng), "any": float(anyone.mean()), "rescue_given_original_wrong": float(np.mean(rescue)),
               "agree_share": float(agree.mean()), "accuracy_when_agree": float(base[agree].mean()), "accuracy_when_differ": float(base[~agree].mean()),
               "changed_answer_share": float(np.mean([any(a != g[0] for a in g) for g in got]))}
        summary["panels"][split] = out
        print(split, json.dumps(out), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
