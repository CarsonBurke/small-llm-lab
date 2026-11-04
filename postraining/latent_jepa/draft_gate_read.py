"""Is a gated draft checkpoint's emit using what it reads (CUDA; queue through mlq)?

The same weights and prompts, deterministic, emitting: gates as trained, gates zeroed (no block reads an earlier one), and
another prompt's thoughts in place of the row's own. Own minus zeroed is what reading is worth at these weights, whatever
training did to the shared matrices; own minus foreign is how much of that depends on the row's own content. ``g`` is the
gate's actual value, w.q + b per head, at the queries past every thought."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .drafts import DraftLayout, OracleDraftEnv, draft_answers, last_step, step_leaks
from .env import TextEnv, load_pretrained
from .text import think_columns
from .think_attribution_probe import paired
from .think_interface_probe import donors
from .think_necessity import policy_at

SCHEMA = "latent_draft_gate_read/v1"


def gated_blocks(actor) -> list:
    return [m for m in actor.modules() if getattr(m, "reads_after", None) is not None]


@contextmanager
def closed_gates(actor):
    blocks = gated_blocks(actor)
    held = [(b.gate_w.detach().clone(), b.gate_b.detach().clone()) for b in blocks]
    try:
        for b in blocks:
            b.gate_w.detach().zero_()
            b.gate_b.detach().zero_()
        yield
    finally:
        for b, (w, g) in zip(blocks, held):
            b.gate_w.detach().copy_(w)
            b.gate_b.detach().copy_(g)


@contextmanager
def recorded_gates(actor, out: list):
    """Each gated block's (B, heads) g at the queries past every thought, into ``out`` as (layer, tensor)."""
    blocks = gated_blocks(actor)
    for layer, b in enumerate(blocks):
        def wrapped(q, k, v, mask, past, inner=b.gated_attention, b=b, layer=layer):
            if past >= b.reads_after.stop:
                out.append((layer, (q * b.gate_w[None, :, None]).sum(-1) + b.gate_b[None, :, None]))
            return inner(q, k, v, mask, past)
        b.gated_attention = wrapped
    try:
        yield
    finally:
        for b in blocks:
            del b.gated_attention


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path")
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--splits", nargs="+", choices=("dev", "sealed"), required=True)
    ap.add_argument("--modules", nargs="+", help="read only these modules (the panel is drawn first, so it stays the bench's)")
    ap.add_argument("--deployed-std", type=float, help="an oracle checkpoint read with block 0 the policy's own answer at this std (0: its mean), no gold")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "checkpoints": {}}
    for label, path in (c.split("=", 1) for c in args.checkpoint):
        contract = torch.load(path, map_location="cpu", weights_only=False)["contract"]["think"]
        drafts = contract["drafts"]
        layout = DraftLayout(drafts["blocks"], drafts["width"], drafts.get("reversed", False))
        actor, _, decoder, slots, _, iteration, digest = policy_at(pre, label, path, args, device, refuse_drafts=False)
        common = dict(think=slots, think_positions=contract.get("positions", 0), own_thought_rows=True, thought_noise=False)
        env = (OracleDraftEnv(corpus, pre.env.max_answer, layout=layout, reliability=drafts.get("oracle_reliability", 1.), near_miss=drafts.get("oracle_near_miss", False), own_foil=drafts.get("oracle_own_foil", False), content=drafts.get("oracle_content", "answer"),
                              deployed=args.deployed_std is not None, own_std=args.deployed_std or 0., **common) if drafts.get("oracle_first")
               else TextEnv(corpus, pre.env.max_answer, draft_period=layout.period, **common))
        report = {"path": path, "sha256": digest, "iteration": iteration, "contaminated": bool(drafts.get("oracle_first")) and args.deployed_std is None, "deployed_std": args.deployed_std}
        last_steps = drafts.get("oracle_content", "answer") != "answer" and args.deployed_std is None
        for split in args.splits:
            episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots + env.think_positions).panel(args.per_module, 0)
            if args.modules:
                episodes = episodes.select([i for i, m in enumerate(episodes.modules) if m in args.modules])
            foreign = donors(np.array(episodes.modules))
            own, shut, other, g, decodes = [], [], [], [], []
            with torch.inference_mode():
                for start in range(0, len(episodes), args.chunk):
                    part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
                    with recorded_gates(actor, g):
                        ro = env.rollout(actor, decoder, part)
                    if drafts.get("oracle_content") == "last_step" and args.deployed_std is None:
                        decodes += [row[0] == last_step(m, q, a) for row, m, q, a in zip(draft_answers(ro, decoder, part.vocab, layout), part.modules, part.questions, part.answers)]
                    own.append(ro.rewards.float().cpu())
                    with closed_gates(actor):
                        shut.append(env.rollout(actor, decoder, part).rewards.float().cpu())
                    # A foreign block is the control only if it is another prompt's final reduction, not its free thoughts.
                    donor = (env.rollout if last_steps else lambda *a: TextEnv.rollout(env, *a))(actor, decoder, episodes.select(foreign[start:start + len(part)]))
                    cols = think_columns(donor.prompt_latents.shape[1], donor.think)
                    other.append(TextEnv.rollout(env, actor, decoder, part, think_forced=donor.prompt_latents[:, cols],
                                                 think_override=torch.ones(donor.think, dtype=torch.bool, device=device)).rewards.float().cpu())
            rng = np.random.default_rng(0)
            own, shut, other = (torch.cat(x).numpy() for x in (own, shut, other))
            report[split] = {"n": len(own), "own": float(own.mean()), "gates_zeroed": float(shut.mean()), "foreign": float(other.mean()),
                             "own_minus_zeroed": paired(own, shut, rng), "own_minus_foreign": paired(own, other, rng),
                             "g_abs": {str(l): float(torch.cat([x.abs().flatten() for m, x in g if m == l]).mean()) for l in {m for m, _ in g}},
                             "g_mean": {str(l): float(torch.cat([x.flatten() for m, x in g if m == l]).mean()) for l in {m for m, _ in g}}}
            if last_steps:
                steps = [last_step(m, q, a) for m, q, a in zip(episodes.modules, episodes.questions, episodes.answers)]
                clean = np.array([s is not None and not step_leaks(s, a) for s, a in zip(steps, episodes.answers)])
                with open(args.out / f"rows_{label}_{split}.jsonl", "w") as f:
                    for i, s in enumerate(steps):
                        f.write(json.dumps({"module": episodes.modules[i], "question": episodes.questions[i], "target": episodes.answers[i], "step": s, "clean": bool(clean[i]), "own": float(own[i]), "zeroed": float(shut[i]), "foreign": float(other[i])}) + "\n")
                report[split] |= {"block_decodes": float(np.mean(decodes)) if decodes else None, "clean_n": int(clean.sum()), "clean_own": float(own[clean].mean()), "clean_gates_zeroed": float(shut[clean].mean()), "clean_foreign": float(other[clean].mean()),
                                  "clean_own_minus_zeroed": paired(own[clean], shut[clean], rng), "clean_own_minus_foreign": paired(own[clean], other[clean], rng)}
            print(label, split, json.dumps(report[split]), flush=True)
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
