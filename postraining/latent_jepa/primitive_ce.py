"""Can supervised CE teach this policy primitives RL did not (CUDA; queue through mlq)?

K = 0 only, from a noise-free RL checkpoint. Each batch is train prompts, verified parser steps and small-integer
cells, teacher-forced with half of the answer inputs replaced by the predictor's own detached means, as pretraining
did. No rollout, no credit crossing a generated token. Afterwards ``primitive_table`` and ``chain_ceiling`` read the
checkpoint in the same job. Reading rule: NOTES.md 2026-11-02."""

from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

ROWS = (("plan", 64), ("steps", 32), ("table", 32))
SELF_FEED_FRACTION = .5  # the parent's pretraining value
MAX_ONE_OP_QUESTION = 64  # longer train questions are not one operation; parsing all 2.1M would cost minutes


class Cycle:
    """Indices of one source without replacement, reshuffled each pass."""

    def __init__(self, size: int, seed: int):
        self.size, self.rng, self.at = size, np.random.default_rng(seed), size
        self.order = np.arange(size)

    def take(self, n: int) -> np.ndarray:
        out = []
        while n:
            if self.at == self.size:
                self.order, self.at = self.rng.permutation(self.size), 0
            part = self.order[self.at:self.at + n]
            out.append(part)
            self.at += len(part)
            n -= len(part)
        return np.concatenate(out)


def self_fed_inputs(e: torch.Tensor, mu: torch.Tensor, targets: torch.Tensor, pick: torch.Tensor) -> torch.Tensor:
    """Encodings with chosen answer inputs replaced: output t, which predicts input t + 1, feeds it when t has a target."""
    fed = (pick & targets[:, :-1]).unsqueeze(-1)
    return torch.cat([e[:, :1], torch.where(fed, mu[:, :-1].to(e.dtype), e[:, 1:])], 1)


def normal_form(tree) -> tuple | None:
    """One operation up to commuting + and * and writing a - b as a + -b; None for anything else."""
    from .chain_ceiling import Op

    if not (isinstance(tree, Op) and isinstance(tree.left, Fraction) and isinstance(tree.right, Fraction)):
        return None
    if tree.op == "-":
        return ("+", *sorted((tree.left, -tree.right)))
    return (tree.op, *sorted((tree.left, tree.right))) if tree.op in "+*" else (tree.op, tree.left, tree.right)


def question_form(question: str) -> tuple | None:
    from .chain_ceiling import parse

    return normal_form(parse(question)) if len(question) <= MAX_ONE_OP_QUESTION else None


def held_forms() -> set[tuple]:
    """Every operation whose table cell is in the hash holdout: its other spellings are held out with it."""
    from .build_step_bank import is_table_holdout
    from .chain_ceiling import parse
    from .primitive_table import table

    return {normal_form(parse(q)) for q, _, _ in table() if is_table_holdout(q)}


def without_held(episodes, held: set[tuple]):
    return episodes.select(np.array([i for i, q in enumerate(episodes.questions) if question_form(q) not in held]))


def read_table(env, actor, decoder, held: set[tuple]) -> dict:
    """Small-integer accuracy per op on cells no training row poses in any parsed spelling, and on the rest."""
    from .chain_ceiling import ask, parse, read_answer
    from .primitive_table import table

    rows = table()
    got = ask(env, actor, decoder, [q for q, _, _ in rows])
    right = np.array([read_answer(a) == v for a, (_, v, _) in zip(got, rows)])
    ops = np.array([o for _, _, o in rows])
    strict = np.array([normal_form(parse(q)) in held for q, _, _ in rows])
    return {o: {"held": float(right[strict & (ops == o)].mean()), "held_n": int((strict & (ops == o)).sum()),
                "trained": float(right[~strict & (ops == o)].mean()), "trained_n": int((~strict & (ops == o)).sum())} for o in "+-*/"}


def read_chain(env, actor, decoder, rows: list[dict], trained: set[str], held: set[tuple]) -> dict:
    """Chain and direct on expression prompts, split by whether every gold step was literally trained."""
    from .build_step_bank import steps_of
    from .chain_ceiling import EXPRESSION_MODULES, run_panel, verified

    expression = [r for r in rows if r["module"] in EXPRESSION_MODULES and verified(r["question"], r["target"]) is not None]
    def seen(r):
        return all(q in trained and question_form(q) not in held for q, _, _ in steps_of(verified(r["question"], r["target"])))
    out = {}
    for name, part in (("all_steps_trained", [r for r in expression if seen(r)]), ("some_step_unseen", [r for r in expression if not seen(r)])):
        if part:
            r = run_panel(env, actor, decoder, part)
            out[name] = {"n": len(part), "chain": float(r["chain"].mean()), "direct": float(r["direct"].mean()), "step_accuracy": float(r["step_right"].mean())}
    return out


def bank(env, path: Path):
    from .runs import sha256_file
    from .text import Episodes

    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["corpus_manifest_sha256"] != env.corpus.manifest_sha256 or manifest["outputs"]["steps.parquet"]["sha256"] != sha256_file(path / "steps.parquet"):
        raise SystemExit(f"{path}: not a bank of this corpus, or changed since built")
    return Episodes.from_frame(env.vocab, pd.read_parquet(path / "steps.parquet")).fitting(env.corpus.seq_len, env.corpus.slots), sha256_file(path / "manifest.json")


class Forward(nn.Module):
    def __init__(self, actor, decoder):
        super().__init__()
        self.actor, self.decoder = actor, decoder

    def forward(self, inputs, positions, mask):
        mu = self.actor.predict(inputs, positions=positions, mask=mask, track=False)[0]
        return mu, self.decoder(mu).float()


def panel(env, rows: list[dict]):
    from .text import Episodes

    frame = pd.DataFrame({"question": [r["question"] for r in rows], "answer": [r["target"] for r in rows],
                          "module": [r["module"] for r in rows], "gradable": [True] * len(rows)})
    return Episodes.from_frame(env.corpus.vocab, frame)


@torch.no_grad()
def bench(env, actor, decoder, rows: list[dict]) -> list[dict]:
    episodes = panel(env, rows)
    out = []
    for at in range(0, len(rows), 256):
        ro = env.rollout(actor, decoder, episodes.select(np.arange(at, min(at + 256, len(rows)))))
        for r, answer, reward in zip(rows[at:at + 256], ro.answers, ro.rewards.tolist()):
            out.append({"module": r["module"], "question": r["question"], "target": r["target"], "answer": answer, "reward": float(reward)})
    return out


def write_rows(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv=None):
    from . import chain_ceiling, primitive_table
    from .env import TextEnv, load_pretrained
    from .model import padded_layout
    from .rl import actor_optimizers, set_matrix_momentum
    from .runs import Run
    from .sft_onepass import gold_batch
    from .think_necessity import policy_at

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--parent-run", type=Path, required=True, help="the checkpoint's run, for its panels and outcomes")
    ap.add_argument("--parent-iter", type=int, required=True)
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--train-seconds", type=float, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--matrix-lr", type=float, required=True)
    ap.add_argument("--bench-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--matrix-momentum", type=float, default=.95)
    ap.add_argument("--matrix-momentum-start", type=float, default=.85)
    ap.add_argument("--matrix-momentum-warmup", type=int, default=300)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("primitive CE requires CUDA; no CPU fallback")
    if args.run_dir.exists():
        raise SystemExit("primitive CE requires a fresh run directory")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm="latent")
    env = TextEnv(pre.env.corpus, pre.env.max_answer)
    args.think_slots = 0
    actor, std, decoder, slots, _, parent_iter, digest = policy_at(pre, "parent", str(args.checkpoint), args, device)
    if slots != 0 or parent_iter != args.parent_iter:
        raise SystemExit("the parent must be a K = 0 checkpoint at --parent-iter")
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["contract"]
    steps, steps_digest = bank(env, args.steps)
    table, table_digest = bank(env, args.table)
    held = held_forms()
    sources = {"plan": without_held(env.train, held), "steps": without_held(steps, held), "table": without_held(table, held)}
    trained = {*sources["steps"].questions, *sources["table"].questions}
    print({name: len(source) for name, source in sources.items()}, f"held forms {len(held)}", flush=True)
    held_dev = [json.loads(l) for l in open(args.parent_run / f"outcomes_dev_iter{args.parent_iter}.jsonl")]
    held_sealed = [json.loads(l) for l in open(args.parent_run / "outcomes_sealed.jsonl")]
    contract = {**{k: parent[k] for k in ("arm", "data", "model", "policy", "decoder_policy")}, "stage": "primitive_ce",
                "parents": {"pretrain": pre.digest, "init": digest},
                "primitive_ce": {"rows": dict(ROWS), "lr": args.lr, "matrix_lr": args.matrix_lr, "train_seconds": args.train_seconds, "seed": args.seed,
                                 "self_feed_fraction": SELF_FEED_FRACTION, "held_forms": len(held), "source_rows": {k: len(v) for k, v in sources.items()}, "steps_manifest": steps_digest, "table_manifest": table_digest,
                                 "trainable": ["predictor_in", "predictor", "mu_proj"]}}
    run = Run(args.run_dir, contract, args.run_dir / "tensorboard")
    for name in ("predictor_in", "predictor", "mu_proj"):
        getattr(actor, name).requires_grad_(True)
    params = [p for p in actor.parameters() if p.requires_grad]
    adam, matrix = actor_optimizers(actor, params, [], optimizer="normuon", actor_lr=args.lr, std_lr=args.lr, matrix_lr=args.matrix_lr)
    forward = torch.compile(Forward(actor, decoder), fullgraph=True, dynamic=False)
    width = actor.cfg.max_len
    cycles = {name: Cycle(len(sources[name]), [args.seed, i]) for i, name in enumerate(sources)}
    generator = torch.Generator(device).manual_seed(args.seed)

    def read(it: int, final: bool = False):
        rows = bench(env, actor, decoder, held_dev)
        write_rows(args.run_dir / f"outcomes_dev_iter{it}.jsonl", rows)
        values = {"dev": float(np.mean([r["reward"] for r in rows]))}
        if it == 0 and (flips := sum(r["reward"] != h["reward"] for r, h in zip(rows, held_dev))):
            raise SystemExit(f"iter 0 differs from {args.parent_run} on {flips} dev prompts")
        if final:
            rows = bench(env, actor, decoder, held_sealed)
            write_rows(args.run_dir / "outcomes_sealed.jsonl", rows)
            values["sealed"] = float(np.mean([r["reward"] for r in rows]))
        run.log(it, values, "bench")
        print(f"bench iter={it} {values}", flush=True)

    read(0)

    def strict_read(name: str):
        with torch.no_grad():
            out = {"table": read_table(env, actor, decoder, held),
                   "chain": {"dev": read_chain(env, actor, decoder, held_dev, trained, held), "sealed": read_chain(env, actor, decoder, held_sealed, trained, held)}}
        (args.run_dir / f"strict_read_{name}.json").write_text(json.dumps(out, indent=2))
        print(f"strict {name} {json.dumps(out)}", flush=True)

    strict_read("parent")
    seconds, it = 0.0, 0
    while seconds < args.train_seconds:
        tick = time.perf_counter()
        parts = [sources[name].select(cycles[name].take(n)) for name, n in ROWS]
        batches = [gold_batch(part, env.corpus.slots, width, device) for part in parts]
        tokens, valid, targets = (torch.cat(xs) for xs in zip(*batches))
        key_valid = valid[:, :-1]
        positions, mask = padded_layout(key_valid, width)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            e = actor.encode(tokens[:, :-1], key_valid)
            mu, _ = forward(e, positions, mask)
        pick = torch.rand(e.shape[0], e.shape[1] - 1, device=device, generator=generator) < SELF_FEED_FRACTION
        inputs = self_fed_inputs(e, mu, targets[:, :e.shape[1]], pick)
        with torch.autocast("cuda", torch.bfloat16):
            _, logits = forward(inputs, positions, mask)
        ce = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none") * targets
        loss = ce.sum() / targets.sum()
        adam.zero_grad(set_to_none=True)
        matrix.zero_grad(set_to_none=True)
        loss.backward()
        set_matrix_momentum(matrix, it, args)
        adam.step()
        matrix.step()
        it += 1
        torch.cuda.synchronize()
        seconds += time.perf_counter() - tick
        if it % 100 == 0:
            at, values = 0, {"loss": float(loss.detach()), "train_seconds": seconds}
            for name, n in ROWS:
                values[f"ce/{name}"] = float(ce[at:at + n].sum() / targets[at:at + n].sum())
                at += n
            run.log(it, values)
        if it % args.bench_every == 0:
            read(it)
    read(it, final=True)
    strict_read("final")
    state = {"contract": contract, "actor": actor.state_dict(), "thought_std": std.state_dict(), "decoder": decoder.state_dict(),
             "iter": it, "train_seconds": seconds, "source_parent": digest}
    print(f"final.pt sha256 {run.save(state, 'final.pt')}, iter {it}, {seconds:.1f} s", flush=True)
    final = str(args.run_dir / "final.pt")
    primitive_table.main(["--out", str(args.run_dir / "table_read"), "--pretrain", str(args.pretrain), "--checkpoint", final])
    chain_ceiling.main(["--out", str(args.run_dir / "chain_read"), "--pretrain", str(args.pretrain), "--checkpoint", final, "--run", str(args.run_dir), "--dev-iter", str(it)])
    run.close()


if __name__ == "__main__":
    main()
