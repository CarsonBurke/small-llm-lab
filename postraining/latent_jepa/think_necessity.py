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
- ``answer_mean``: every answer latent is its mean, the thoughts drawn
  (the answer noise's share; sampled runs only, the deterministic run is
  the control's). A sampled decoder still draws its tokens.
- ``zero``: every slot fed the zero latent.
- ``foreign``: every slot fed another prompt's thoughts (a fixed
  derangement of the panel; the same draw index for sampled rows), from
  the control run.
- ``foreign_slot{j}``: slot j alone fed the other prompt's thought j.
- ``no_think``: the zero-slot prompt (no thinking slots at all). Its
  sampled runs first take (and discard) the K thought draws the control
  takes, so its answer draws are the control's too.
- ``panel_mean``: every slot fed the panel's mean thought at that slot
  (over prompts, and draws for sampled rows): the prompt-independent,
  on-distribution input. ``foreign`` < ``panel_mean`` < ``control`` reads
  as prompt-specific content beyond generic activation; ``panel_mean``
  near ``control`` as thoughts that carry little about the prompt.
- ``token_swap``: every slot fed another prompt's thought from the same
  slot (and draw index) whose nearest token (the decoder's argmax) is the
  same: on the thought distribution, token identity kept, the
  prompt-specific residual swapped. A (slot, token) no other prompt shares
  keeps its own thought; ``coverage`` reports the swapped fraction.
- ``residual_swap``: every slot fed c(z) + (z_f - c(z_f)), its own nearest
  token's prototype c(z) plus the residual of the ``foreign`` prompt's
  thought z_f: token identity kept at a typical magnitude, the non-token
  residual swapped (``token_kept`` reports how often the argmax survives).
  Neither swap re-runs the thoughts: both feed the control's (open loop).
  "Token" is the decoder's prototype geometry, which ``--train-decoder``
  checkpoints move away from the encoder's anchor.
- ``std_x{s}`` (``STD_SCALES``): every draw, thoughts and answers, at s
  times the policy's sigma(h) on the same noise (sampled runs only): the
  outcome's sensitivity to the exploration scale at fixed weights.

Every Gaussian draw is still taken under an ablation, so the answer draws
are the control's (common random numbers): each paired difference is the
ablation's effect at these weights, without the noise both share (the
noise-by-intervention interaction remains, inside the question
bootstrap). The module-stratified bootstrap over questions is the
uncertainty; each module's own effect is reported too, uncorrected.
``PRIMARY`` contrasts (deterministic and sampled) carry Holm-adjusted
bootstrap p-values; every other contrast and module is exploratory.

What this can show: whether answers depend on the thoughts, on their
prompt-specific content, and on more than their token identity. It cannot
show that the thoughts compute: ``zero`` and ``no_think`` are off the RL
distribution (``no_think`` also shifts the answer's positions by K), and
``foreign`` injects misleading content.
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
from .drafts import DraftLayout
from .gated_reader import add_gates
from .rl import BENCH_CHUNK, BENCH_SEED_DOMAIN, DECODE_SEED_DOMAIN, bench_metrics
from .runs import sha256_file

SCHEMA = "latent_think_necessity/v2"
DERANGEMENT_SEED = 0
SWAP_SEED = 1
PRIMARY = ("mean", "panel_mean", "foreign", "token_swap", "residual_swap", "no_think")
STD_SCALES = (0.5, 2.0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True, help="the RL runs' parent pretraining final.pt")
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="label=path of a latent RL latest.pt or milestone_iter{N}.pt (final.pt keeps the actor "
                         "under 'model', not 'actor'), or label=parent (the pretrained "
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


def policy_at(pre, label: str, path: str, args, device, refuse_drafts: bool = True):
    """(actor, std head, decoder, slots, decode_sample, iteration, digest) of a checkpoint."""
    base = pre.model
    decoder, _ = load_grader(None, base, device)
    actor = copy.deepcopy(base).eval().requires_grad_(False)
    if path == "parent":
        std = P.ThoughtStd(base.cfg.dim, base.cfg.latent_dim, args.initial_std).to(device).eval()
        return actor, std, decoder, args.think_slots, True, 0, pre.digest
    state = torch.load(path, map_location=device, weights_only=False)
    contract = state["contract"]
    if contract["stage"] not in ("rl", "primitive_ce") or contract["arm"] != "latent" or contract["parents"]["pretrain"] != pre.digest:
        raise SystemExit(f"{label}: not a latent policy checkpoint of --pretrain")
    if refuse_drafts and contract.get("think", {}).get("drafts") is not None:
        raise SystemExit(f"{label}: this probe's rollouts lack the draft layout; use draft_gate_read")
    if contract.get("think", {}).get("thought_rows") == "own":
        drafts = contract["think"].get("drafts")
        if drafts is None:
            actor.predictor.add_thought_rows(contract["think"]["slots"])
        else:
            layout = DraftLayout(drafts["blocks"], drafts["width"])
            actor.predictor.add_draft_rows(0, layout.row_offsets(device), layout.period)  # the state's rows replace these
        if contract["think"].get("gated"):
            add_gates(actor, None if drafts is None else layout.period)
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


def nearest_tokens(decoder, z: torch.Tensor) -> torch.Tensor:
    """(..., k) latents -> (...) their nearest prototype's token (the
    prototype decoder's argmax)."""
    return decoder(z).argmax(-1)


def token_swap_sources(tokens: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """(R, K) nearest tokens of R = prompts x ``draws`` rows (prompt-major)
    -> (R, K) source row per row and slot: a random derangement within each
    (draw index, slot, token) class, whose rows are distinct prompts; a
    class of one keeps its own row."""
    rows, slots = tokens.shape
    rng = np.random.default_rng(seed)
    source = np.repeat(np.arange(rows)[:, None], slots, 1)
    draw = np.arange(rows) % draws
    for s in range(slots):
        keys = draw * (int(tokens.max()) + 1) + tokens[:, s]
        order = np.argsort(keys, kind="stable")
        bounds = np.flatnonzero(np.diff(keys[order])) + 1
        for members in np.split(order, bounds):
            if len(members) > 1:
                perm = rng.permutation(members)
                source[perm, s] = np.roll(perm, -1)
    return source


def residual_swap(decoder, z: torch.Tensor, z_foreign: torch.Tensor) -> torch.Tensor:
    """c(z) + (z_f - c(z_f)): each latent's nearest prototype plus the
    foreign latent's residual from its own."""
    protos = decoder.prototypes.float()
    return protos[nearest_tokens(decoder, z)] + z_foreign - protos[nearest_tokens(decoder, z_foreign)]


def token_stats(decoder, z: torch.Tensor, answers: torch.Tensor, answer_tokens: torch.Tensor,
                answer_valid: torch.Tensor) -> dict:
    """Per slot of (R, K, k) thoughts: their nearest tokens' distinct count,
    entropy (nats) and modal share over the rows, and the mean distance to
    the nearest prototype; for scale, the answer latents' mean distance to
    their decoded token's prototype."""
    protos = decoder.prototypes.float()
    tokens = nearest_tokens(decoder, z)
    out = {"slots": []}
    for s in range(z.shape[1]):
        _, counts = tokens[:, s].unique(return_counts=True)
        p = counts.double() / counts.sum()
        out["slots"].append({"distinct": int(len(counts)), "entropy": float(-(p * p.log()).sum()),
                             "modal_share": float(p.max()),
                             "distance": float((z[:, s] - protos[tokens[:, s]]).norm(dim=-1).mean())})
    out["answer_distance"] = float((answers - protos[answer_tokens]).norm(dim=-1)[answer_valid].mean())
    return out


class ScaledStd(torch.nn.Module):
    """``std``'s sigma(h) times ``scale``."""

    def __init__(self, std, scale: float):
        super().__init__()
        self.std, self.scale = std, scale

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.std(h) * self.scale


def burn_thought_draws(gen: torch.Generator, rows: int, slots: int, k: int, device) -> torch.Generator:
    """Take the K thought draws a thinking run takes before its answer
    (``text.episode_rollout``: one (rows, k) draw per slot), so a zero-slot
    run on ``gen`` draws the thinking run's answer noise."""
    for _ in range(slots):
        torch.randn(rows, k, device=device, generator=gen)
    return gen


@torch.no_grad()
def decide_all(actor, std, decoder, env: TextEnv, plain: TextEnv, episodes, samples: int, seed: int,
               decode_sample: bool) -> dict[str, dict]:
    """Each condition's per-prompt outcomes, ``rl.decide``'s keys."""
    device = next(actor.parameters()).device
    slots = env.think
    n = len(episodes)
    source = torch.as_tensor(derangement(n, DERANGEMENT_SEED), device=device)
    every = torch.ones(slots, dtype=torch.bool, device=device)
    if not hasattr(decoder, "prototypes"):
        raise SystemExit("the token swaps read a prototype decoder")
    names = (["control", "mean", "answer_mean", "panel_mean", "zero", "foreign"]
             + [f"foreign_slot{j}" for j in range(slots)]
             + ["no_think", "token_swap", "residual_swap"] + [f"std_x{s:g}" for s in STD_SCALES])
    diagnostics = {}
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
    record("answer_mean", det, 1)
    for s in STD_SCALES:
        record(f"std_x{s:g}", det, 1)
    record("zero", env.rollout(actor, decoder, episodes, think_forced=torch.zeros_like(det_thoughts),
                               think_override=every), 1)
    record("foreign", env.rollout(actor, decoder, episodes, think_forced=det_thoughts[source], think_override=every), 1)
    for j in range(slots):
        record(f"foreign_slot{j}", env.rollout(actor, decoder, episodes, think_forced=det_thoughts[source],
                                               think_override=one_hot(j)), 1)
    record("no_think", plain.rollout(actor, decoder, episodes), 1)

    def swaps(z: torch.Tensor, z_foreign: torch.Tensor, draws: int, seed: int, key: str):
        """(panel mean, token swap, residual swap) thoughts of (R, K, k) ``z``."""
        tokens = nearest_tokens(decoder, z)
        src = torch.as_tensor(token_swap_sources(tokens.cpu().numpy(), draws, seed), device=device)
        swapped = z[src, torch.arange(slots, device=device)]
        residual = residual_swap(decoder, z, z_foreign)
        diagnostics[key] = {"token_swap_coverage": float((src != torch.arange(len(z), device=device)[:, None])
                                                          .double().mean()),
                            "residual_swap_token_kept": float((nearest_tokens(decoder, residual) == tokens)
                                                              .double().mean())}
        return z.mean(0, keepdim=True).expand_as(z), swapped, residual

    for c, forced in zip(("panel_mean", "token_swap", "residual_swap"),
                         swaps(det_thoughts, det_thoughts[source], 1, SWAP_SEED, "deterministic")):
        record(c, env.rollout(actor, decoder, episodes, think_forced=forced.contiguous(), think_override=every), 1)
    answer_tokens = nearest_tokens(decoder, det.latents)
    diagnostics["thought_tokens"] = token_stats(decoder, det_thoughts, det.latents, answer_tokens, det.valid)

    # The policy draws: the control first (the foreign thoughts' source), chunk by chunk on the bench's seeds.
    chunks = [np.arange(s, min(s + BENCH_CHUNK, n)) for s in range(0, n, BENCH_CHUNK)]

    def sample(e, c, part, burn: bool = False, scale: float = 1.0, **kw):
        gen = torch.Generator(device=device).manual_seed(seed + c)
        if burn:
            burn_thought_draws(gen, len(part) * samples, slots, det_thoughts.shape[-1], device)
        tokens = torch.Generator(device=device).manual_seed(DECODE_SEED_DOMAIN + seed + c) if decode_sample else None
        return e.rollout(actor, decoder, part, std=std if scale == 1.0 else ScaledStd(std, scale), generator=gen,
                         group=samples, decode_generator=tokens, **kw)

    drawn = torch.zeros(n, samples, slots, det_thoughts.shape[-1], device=device)
    for c, idx in enumerate(chunks):
        ro = sample(env, c, episodes.select(idx))
        drawn[idx] = thoughts(ro).view(len(idx), samples, slots, -1)
        record("control", ro, samples)
    # The sampled swaps over the whole panel's draws (classes span chunks), prompt-major rows.
    flat = drawn.reshape(n * samples, slots, -1)
    sampled_mean, sampled_token, sampled_residual = (
        x.reshape(n, samples, slots, -1) for x in swaps(flat, drawn[source].reshape(n * samples, slots, -1),
                                                        samples, SWAP_SEED + 1, "sampled"))
    for c, idx in enumerate(chunks):
        part = episodes.select(idx)
        foreign = drawn[source[torch.as_tensor(idx, device=device)]].reshape(len(idx) * samples, slots, -1)
        record("mean", sample(env, c, part, thought_noise=False), samples)
        record("answer_mean", sample(env, c, part, answer_noise=False), samples)
        record("zero", sample(env, c, part, think_forced=torch.zeros_like(foreign), think_override=every), samples)
        record("foreign", sample(env, c, part, think_forced=foreign, think_override=every), samples)
        for j in range(slots):
            record(f"foreign_slot{j}", sample(env, c, part, think_forced=foreign, think_override=one_hot(j)), samples)
        record("no_think", sample(plain, c, part, burn=True), samples)
        at = torch.as_tensor(idx, device=device)
        for name, forced in (("panel_mean", sampled_mean), ("token_swap", sampled_token),
                             ("residual_swap", sampled_residual)):
            record(name, sample(env, c, part, think_forced=forced[at].reshape(len(idx) * samples, slots, -1),
                                think_override=every), samples)
        for s in STD_SCALES:
            record(f"std_x{s:g}", sample(env, c, part, scale=s), samples)
    return out, diagnostics


METRICS = ("deterministic", "sampled", "pass_at_samples")


def paired(a: dict, b: dict, modules: list[str], rng: np.random.Generator, draws: int = 2000) -> dict:
    """a - b per question (det, sampled mean, pass@k), module-stratified
    bootstrap 95% and two-sided bootstrap p-value (the share of resampled
    means on the far side of 0, doubled, with the +1 correction);
    ``modules`` each module's own mean and bootstrap 95%."""
    def per_question(d):
        s = np.asarray(d["sampled_rewards"], dtype=np.float64)
        return np.stack([np.asarray(d["reward"], dtype=np.float64), s.mean(1), (s.max(1) > 0).astype(np.float64)], 1)
    diff = per_question(a) - per_question(b)
    mods = np.asarray(modules)
    names = sorted(set(modules))
    strata = [diff[mods == m] for m in names]
    picks = [[rng.integers(0, len(v), len(v)) for _ in range(draws)] for v in strata]
    per = [np.stack([v[i].mean(0) for i in pick]) for v, pick in zip(strata, picks)]
    weights = np.asarray([len(v) for v in strata], dtype=np.float64) / len(diff)
    boots = np.einsum("m,mdj->dj", weights, np.stack(per))
    lo, hi = np.percentile(boots, [2.5, 97.5], 0)
    tail = np.minimum((boots <= 0).sum(0), (boots >= 0).sum(0))
    p = np.minimum(1.0, 2 * (tail + 1) / (draws + 1))
    out = {name: {"mean": float(diff[:, j].mean()), "lo": float(lo[j]), "hi": float(hi[j]), "p": float(p[j])}
           for j, name in enumerate(METRICS)}
    out["modules"] = {}
    for m, v, b in zip(names, strata, per):
        mlo, mhi = np.percentile(b, [2.5, 97.5], 0)
        out["modules"][m] = {name: {"mean": float(v[:, j].mean()), "lo": float(mlo[j]), "hi": float(mhi[j])}
                             for j, name in enumerate(METRICS)} | {"questions": len(v)}
    return out


def holm(p: dict) -> dict:
    """Holm step-down adjusted p-values of a family {name: p}."""
    order = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p[name]))
        out[name] = running
    return out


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
        out, diagnostics = decide_all(actor, std, decoder, env, plain, episodes, args.samples, seed, decode_sample)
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
                  "decode_sample": decode_sample, "reference_reproduced": label in args.reference,
                  "diagnostics": diagnostics, "conditions": {}}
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
                      f"{k} {delta[k]['mean']:+.4f} [{delta[k]['lo']:+.4f}, {delta[k]['hi']:+.4f}]" for k in METRICS)),
                  flush=True)
        family = {f"{c}/{m}": report["conditions"][c]["minus_control"][m]["p"] for c in PRIMARY
                  for m in ("deterministic", "sampled")}
        report["primary_holm"] = holm(family)
        summary["checkpoints"][label] = report
        (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
