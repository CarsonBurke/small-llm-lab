"""Latent-step necessity and per-slot credit at fixed weights.

A latent RL checkpoint's dev panel, decided by ``rl.decide``'s protocol
(the deterministic run in one batch, ``samples`` policy draws per prompt
in ``BENCH_CHUNK`` chunks on the bench's seeds), under thought ablations
(``text.episode_rollout``'s ``think_forced`` / ``think_override`` /
``thought_noise``):

- ``control``: the policy. Its outcomes are the run's bench at the same
  iteration, draw for draw (``--reference`` checks it).
- ``mean``: every free thought is its mean (the policy's draws without
  the thought noise; the deterministic run is the control's).
- ``zero``: every slot fed the zero latent.
- ``foreign``: every slot fed another prompt's thoughts (a fixed
  derangement of the panel; the same draw index for sampled rows), from
  the control run.
- ``foreign_slot{j}``: slot j alone fed the other prompt's thought j.
- ``no_think``: the zero-slot prompt (no thinking slots at all).

Every Gaussian draw is still taken under an ablation, so the answer draws
are the control's (common random numbers): each paired difference is the
ablation's effect at these weights, with no trajectory variance. The
bootstrap over questions (module-stratified) is the whole uncertainty.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .env import TextEnv, load_pretrained
from .gate import load_grader
from .rl import BENCH_CHUNK, BENCH_SEED_DOMAIN, DECODE_SEED_DOMAIN, bench_metrics
from .runs import sha256_file

SCHEMA = "latent_think_necessity/v1"
DERANGEMENT_SEED = 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True, help="the RL runs' parent pretraining final.pt")
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="label=path of a latent RL latest.pt / final.pt, or label=parent (the pretrained "
                         "model with --initial-std)")
    ap.add_argument("--reference", action="append", default=[],
                    help="label=path of the run's outcomes_dev_iter*.jsonl at the checkpoint's iteration: "
                         "the control must reproduce it exactly")
    ap.add_argument("--think-slots", type=int, default=8, help="the parent's slots (RL checkpoints carry theirs)")
    ap.add_argument("--initial-std", type=float, default=0.1, help="the parent's thought std")
    ap.add_argument("--per-module", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="the runs' --seed (the bench streams)")
    args = ap.parse_args(argv)
    args.checkpoint = [tuple(c.split("=", 1)) for c in args.checkpoint]
    args.reference = dict(tuple(c.split("=", 1)) for c in args.reference)
    if any(len(c) != 2 for c in args.checkpoint) or len({c[0] for c in args.checkpoint}) != len(args.checkpoint):
        ap.error("--checkpoint takes distinct label=path pairs")
    if not set(args.reference) <= {c[0] for c in args.checkpoint}:
        ap.error("--reference labels name checkpoints")
    return args


def derangement(n: int, seed: int) -> np.ndarray:
    """(n,) source prompt per prompt: a random cyclic shift, no fixed point."""
    order = np.random.default_rng(seed).permutation(n)
    source = np.empty(n, dtype=np.int64)
    source[order] = np.roll(order, -1)
    return source


def policy_at(pre, label: str, path: str, args, device):
    """(actor, std head, decoder, slots, decode_sample, iteration, digest) of a checkpoint."""
    base = pre.model
    decoder, _ = load_grader(None, base, device)
    actor = copy.deepcopy(base).eval().requires_grad_(False)
    if path == "parent":
        std = P.ThoughtStd(base.cfg.dim, base.cfg.latent_dim, args.initial_std).to(device).eval()
        return actor, std, decoder, args.think_slots, True, 0, pre.digest
    state = torch.load(path, map_location=device, weights_only=False)
    contract = state["contract"]
    if contract["stage"] != "rl" or contract["arm"] != "latent" or contract["parents"]["pretrain"] != pre.digest:
        raise SystemExit(f"{label}: not a latent RL checkpoint of --pretrain")
    actor.load_state_dict(state["actor"])
    std = P.ThoughtStd(base.cfg.dim, base.cfg.latent_dim, contract["policy"]["initial_std"]).to(device)
    std.load_state_dict(state["thought_std"])
    if state["decoder"] is not None:
        decoder.load_state_dict(state["decoder"])
    decoder.eval().requires_grad_(False)
    decode_sample = contract["decoder_policy"]["schema"] != "argmax"
    return (actor, std.eval(), decoder, contract.get("think", {}).get("slots", 0), decode_sample,
            int(state["iter"]), sha256_file(Path(path)))


def thoughts(ro) -> torch.Tensor:
    return ro.actions()[0][:, :ro.think]


@torch.no_grad()
def decide_all(actor, std, decoder, env: TextEnv, plain: TextEnv, episodes, samples: int, seed: int,
               decode_sample: bool) -> dict[str, dict]:
    """Each condition's per-prompt outcomes, ``rl.decide``'s keys."""
    device = next(actor.parameters()).device
    slots = env.think
    n = len(episodes)
    source = torch.as_tensor(derangement(n, DERANGEMENT_SEED), device=device)
    every = torch.ones(slots, dtype=torch.bool, device=device)
    names = ["control", "mean", "zero", "foreign"] + [f"foreign_slot{j}" for j in range(slots)] + ["no_think"]
    out = {c: {k: [] for k in ("answer", "reward", "length", "ended", "sampled_answers", "sampled_rewards",
                               "sampled_ended")} for c in names}
    vocab = episodes.vocab

    def record(c, ro, per):
        tokens, valid = ro.tokens.cpu(), ro.valid.cpu()
        lengths, ended = valid.sum(1).tolist(), (tokens == vocab.end_answer).any(1).tolist()
        rewards = ro.rewards.cpu().tolist()
        if per == 1:
            for key, v in zip(("answer", "reward", "length", "ended"), (ro.answers, rewards, lengths, ended)):
                out[c][key] += v
        else:
            for key, v in zip(("sampled_answers", "sampled_rewards", "sampled_ended"), (ro.answers, rewards, ended)):
                out[c][key] += [v[i * per:(i + 1) * per] for i in range(len(v) // per)]

    def one_hot(j):
        return torch.arange(slots, device=device) == j

    # The deterministic runs: mean thoughts by construction (no std), the whole panel in one batch.
    det = env.rollout(actor, decoder, episodes)
    det_thoughts = thoughts(det)
    record("control", det, 1)
    record("mean", det, 1)
    record("zero", env.rollout(actor, decoder, episodes, think_forced=torch.zeros_like(det_thoughts),
                               think_override=every), 1)
    record("foreign", env.rollout(actor, decoder, episodes, think_forced=det_thoughts[source], think_override=every), 1)
    for j in range(slots):
        record(f"foreign_slot{j}", env.rollout(actor, decoder, episodes, think_forced=det_thoughts[source],
                                               think_override=one_hot(j)), 1)
    record("no_think", plain.rollout(actor, decoder, episodes), 1)

    # The policy draws: the control first (the foreign thoughts' source), chunk by chunk on the bench's seeds.
    chunks = [np.arange(s, min(s + BENCH_CHUNK, n)) for s in range(0, n, BENCH_CHUNK)]

    def sample(e, c, part, **kw):
        gen = torch.Generator(device=device).manual_seed(seed + c)
        tokens = torch.Generator(device=device).manual_seed(DECODE_SEED_DOMAIN + seed + c) if decode_sample else None
        return e.rollout(actor, decoder, part, std=std, generator=gen, group=samples, decode_generator=tokens, **kw)

    drawn = torch.zeros(n, samples, slots, det_thoughts.shape[-1], device=device)
    for c, idx in enumerate(chunks):
        ro = sample(env, c, episodes.select(idx))
        drawn[idx] = thoughts(ro).view(len(idx), samples, slots, -1)
        record("control", ro, samples)
    for c, idx in enumerate(chunks):
        part = episodes.select(idx)
        foreign = drawn[source[torch.as_tensor(idx, device=device)]].reshape(len(idx) * samples, slots, -1)
        record("mean", sample(env, c, part, thought_noise=False), samples)
        record("zero", sample(env, c, part, think_forced=torch.zeros_like(foreign), think_override=every), samples)
        record("foreign", sample(env, c, part, think_forced=foreign, think_override=every), samples)
        for j in range(slots):
            record(f"foreign_slot{j}", sample(env, c, part, think_forced=foreign, think_override=one_hot(j)), samples)
        record("no_think", sample(plain, c, part), samples)
    return out


def paired(a: dict, b: dict, modules: list[str], rng: np.random.Generator, draws: int = 2000) -> dict:
    """a - b per question (det, sampled mean, pass@k), module-stratified bootstrap 95%."""
    def per_question(d):
        s = np.asarray(d["sampled_rewards"], dtype=np.float64)
        return np.stack([np.asarray(d["reward"], dtype=np.float64), s.mean(1), (s.max(1) > 0).astype(np.float64)], 1)
    diff = per_question(a) - per_question(b)
    mods = np.asarray(modules)
    strata = [diff[mods == m] for m in sorted(set(modules))]
    boots = np.stack([np.concatenate([v[rng.integers(0, len(v), len(v))] for v in strata]).mean(0)
                      for _ in range(draws)])
    lo, hi = np.percentile(boots, [2.5, 97.5], 0)
    return {name: {"mean": float(diff[:, j].mean()), "lo": float(lo[j]), "hi": float(hi[j])}
            for j, name in enumerate(("deterministic", "sampled", "pass_at_samples"))}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # rl.py's actor precision: the bench's own outcomes
    args.run_dir.mkdir(parents=True, exist_ok=False)
    pre = load_pretrained(args.pretrain, device, arm="latent")
    seed = BENCH_SEED_DOMAIN + (args.seed << 32)
    summary = {"schema": SCHEMA, "pretrain": pre.digest, "derangement_seed": DERANGEMENT_SEED,
               "per_module": args.per_module, "samples": args.samples, "checkpoints": {}}
    for label, path in args.checkpoint:
        actor, std, decoder, slots, decode_sample, iteration, digest = policy_at(pre, label, path, args, device)
        if not slots:
            raise SystemExit(f"{label}: no thinking slots to ablate")
        env = TextEnv(pre.env.corpus, pre.env.max_answer, think=slots)
        plain = TextEnv(pre.env.corpus, pre.env.max_answer)
        corpus = env.corpus
        episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, env.slots).panel(args.per_module, 0)
        out = decide_all(actor, std, decoder, env, plain, episodes, args.samples, seed, decode_sample)
        if label in args.reference:
            ref = [json.loads(line) for line in open(args.reference[label])]
            got = out["control"]
            same = (len(ref) == len(episodes) and all(
                r["question"] == q and r["reward"] == got["reward"][i] and r["sampled_rewards"] == got["sampled_rewards"][i]
                and r["sampled_answers"] == got["sampled_answers"][i] for i, (r, q) in enumerate(zip(ref, episodes.questions))))
            if not same:
                raise SystemExit(f"{label}: the control does not reproduce {args.reference[label]}")
        rng = np.random.default_rng(0)
        report = {"path": path, "sha256": digest, "iteration": iteration, "slots": slots,
                  "decode_sample": decode_sample, "reference_reproduced": label in args.reference, "conditions": {}}
        with open(args.run_dir / f"outcomes_{label}.jsonl", "w") as f:
            for i in range(len(episodes)):
                f.write(json.dumps({"module": episodes.modules[i], "question": episodes.questions[i],
                                    "target": episodes.answers[i],
                                    **{c: {"reward": o["reward"][i], "answer": o["answer"][i],
                                           "sampled_rewards": o["sampled_rewards"][i],
                                           "sampled_answers": o["sampled_answers"][i]} for c, o in out.items()}}) + "\n")
        for c, o in out.items():
            metrics = bench_metrics(o, episodes.answers)
            report["conditions"][c] = {"metrics": metrics, "minus_control": None if c == "control" else
                                       paired(o, out["control"], episodes.modules, rng)}
            delta = report["conditions"][c]["minus_control"]
            print(f"{label} {c}: det {metrics['deterministic_accuracy']:.4f} sampled {metrics['policy_accuracy']:.4f} "
                  f"pass {metrics['pass_at_samples']:.4f}" + ("" if delta is None else "  minus control " + " ".join(
                      f"{k} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in delta.items())), flush=True)
        summary["checkpoints"][label] = report
        (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
