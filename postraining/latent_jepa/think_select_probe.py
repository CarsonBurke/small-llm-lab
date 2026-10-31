"""Headroom for self-refinement at frozen T0 weights (CUDA; queue it through mlq).

Selection: can a learned reader of a sampled answer, without the verifier at test time, choose among a prompt's 16
samples and its mean candidate better than the mean candidate alone? A prompt-only selector scores every candidate of
a prompt alike, so it always ties and picks the mean candidate: it equals det, not a separate control. The controls
are det, majority vote, and a selector that sees only the answer's surface (length and tokens), which can learn an
answer prior but not the model's own state.

Archive: per slot, on T0's misses, does a thought decode to a gold token that neither the prompt nor the row's K=0
answer already holds, against the same read of a same-module donor's gold? Decodability, not use."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import TextEnv, load_pretrained
from .sft_onepass import make_plan
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_interface_probe import donors
from .think_necessity import policy_at

SCHEMA = "latent_think_select/v1"
SEED_DOMAIN = 0x5E1EC7 << 32
DECODE_DOMAIN = 1 << 60
MULTI_OP = ("algebra__linear_1d", "algebra__linear_2d", "algebra__sequence_next_term", "arithmetic__add_sub_multiple",
            "arithmetic__mixed", "arithmetic__mul_div_multiple")
SAMPLES = 16
HIDDEN = 512
EPOCHS = 30
SURFACE_HASH = 256
CANDIDATE_COUNTS = (1, 3, 5, 7, 15)  # samples beside the mean candidate
COST_PROMPTS = 64  # a training batch, so the 16-sample cell is the rollout a training step pays
COST_REPEATS = 3


def candidate_features(actor, std_head, decoder, ro, latent_policy) -> dict[str, torch.Tensor]:
    """Per row: ``model`` the answer latents and final predictor state, the decoder's confidence; ``surface`` only
    the decoded answer: length and hashed tokens."""
    valid = ro.valid
    h = latent_policy(actor, std_head, ro, states=True)[2][:, ro.think:]
    last = (valid.long().cumsum(1).argmax(1)).clamp(min=0)
    rows = torch.arange(len(last), device=last.device)
    count = valid.sum(1, keepdim=True).clamp(min=1).float()
    z = ro.latents.float()
    probs = decoder(z).float().softmax(-1).max(-1).values
    conf = torch.stack([(probs * valid).sum(1) / count[:, 0], probs.masked_fill(~valid, 1).min(1).values], 1)
    length = valid.sum(1, keepdim=True).float() / valid.shape[1]
    model = torch.cat([(z * valid[..., None]).sum(1) / count, z[rows, last], h[rows, last].float(), conf, length], 1)
    hashed = torch.zeros(len(last), SURFACE_HASH, device=z.device)
    hashed.scatter_add_(1, (ro.tokens * 2654435761 % SURFACE_HASH).long(), valid.float())
    return {"model": model, "surface": torch.cat([hashed, length], 1)}


def pool(env, actor, std_head, decoder, decode_sample, prompts, seed, latent_policy, device):
    """(features per arm, det reward (P,), sampled reward (P, 16), det answers, sampled answers), drawn as the bench
    draws its policy samples: sampled latents, then sampled tokens under a sampling decoder."""
    det = env.rollout(actor, decoder, prompts)
    sam = env.rollout(actor, decoder, prompts, std=std_head, group=SAMPLES,
                      generator=torch.Generator(device=device).manual_seed(seed),
                      decode_generator=torch.Generator(device=device).manual_seed(DECODE_DOMAIN + seed) if decode_sample else None)
    a, b = (candidate_features(actor, std_head, decoder, ro, latent_policy) for ro in (det, sam))
    return ({k: (a[k], b[k]) for k in a}, det.rewards.float(), sam.rewards.float().view(-1, SAMPLES),
            det.answers, sam.answers)


def stack(pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    det, sam = pair
    return torch.cat([det[:, None], sam.view(det.shape[0], SAMPLES, -1)], 1)


def fit(x: torch.Tensor, y: torch.Tensor):
    """A 2-layer MLP on standardized features, by BCE on the verifier's label."""
    mean, scale = x.mean(0), x.std(0).clamp(min=1e-4)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, 1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    n = len(x)
    with torch.enable_grad():
        for _ in range(EPOCHS):
            for idx in torch.randperm(n, device=x.device).split(4096):
                loss = F.binary_cross_entropy_with_logits(net((x[idx] - mean) / scale)[:, 0], y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    return lambda z: net((z - mean) / scale)[..., 0]


def selected(score: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
    """(P, C) scores, rewards: the argmax's reward, the first (mean) candidate winning ties."""
    return reward.gather(1, score.argmax(1, keepdim=True))[:, 0]


def majority(answers: list) -> int:
    """The index of the first candidate holding the most common answer; an unparsed answer is a vote like any other,
    and its candidate's reward is zero."""
    return answers.index(Counter(answers).most_common(1)[0][0])


def archive(tokens: np.ndarray, gold: list[set[int]]) -> np.ndarray:
    """(P, K) bool: the thought's decoded token is in that row's gold set."""
    return np.array([[int(t) in g for t in row] for row, g in zip(tokens, gold)])


def measured(rollout) -> dict:
    """Wall seconds (the last of several runs, past graph compilation) and peak reserved GiB of one rollout call."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(COST_REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        ro = rollout()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    return {"seconds": seconds, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "predictor_steps_per_row": float(ro.think + ro.valid.sum(1).float().mean())}


def rollout_costs(env, actor, std_head, decoder, decode_sample, prompts, device) -> dict:
    """The deterministic run and 1 + n candidates on one panel chunk: what inference pays."""
    def sampled():
        return env.rollout(actor, decoder, prompts, std=std_head, group=SAMPLES,
                           generator=torch.Generator(device=device).manual_seed(0),
                           decode_generator=torch.Generator(device=device).manual_seed(1) if decode_sample else None)
    return {"prompts": len(prompts), "det": measured(lambda: env.rollout(actor, decoder, prompts)),
            f"sampled_{SAMPLES}": measured(sampled)}


def main(argv=None):
    from .rl import latent_policy

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--think0", required=True)
    ap.add_argument("--archive", action="append", default=[], help="label=path, or label=parent")
    ap.add_argument("--start", type=int, default=22000)
    ap.add_argument("--batches", type=int, default=256)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer)
    actor, std_head, decoder, _, decode_sample, iteration, digest = policy_at(pre, "think0", args.think0, args, device)
    plan = make_plan(env.train, [corpus.splits[s] for s in ("dev", "sealed")], subset=None, seed=0, prefix=768000)
    trained_on = torch.load(args.think0, map_location="cpu", weights_only=False)["contract"]["prompt_plan"]
    if plan.contract()["order_sha256"] != trained_on["order_sha256"]:
        raise SystemExit("the plan is not the one think0 trained on")
    if args.start < trained_on["prefix"]["size"] // args.prompts + iteration:
        raise SystemExit("--start reaches batches think0 has seen")
    if (args.start + args.batches) * args.prompts > len(plan.indices):
        raise SystemExit("the plan holds too few batches after --start")
    summary = {"schema": SCHEMA, "sha256": digest, "iteration": iteration, "fit_batches": [args.start, args.start + args.batches]}
    rng = np.random.default_rng(0)

    with torch.no_grad():
        xs, ys = {"model": [], "surface": []}, []
        for b in range(args.batches):
            i = args.start + b
            prompts = env.train.select(plan.indices[i * args.prompts:(i + 1) * args.prompts])
            feats, det, sam, _, _ = pool(env, actor, std_head, decoder, decode_sample, prompts, SEED_DOMAIN + i, latent_policy, device)
            for k in xs:
                xs[k].append(stack(feats[k]).flatten(0, 1).float())
            ys.append(torch.cat([det[:, None], sam], 1).flatten())
    y = torch.cat(ys)
    summary["fit_positive"] = float(y.mean())
    scorers = {k: fit(torch.cat(v), y) for k, v in xs.items()}
    del xs, ys

    with torch.no_grad():
        for split in ("dev", "sealed"):
            episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(256, 0)
            modules = np.array(episodes.modules)
            multi = np.isin(modules, MULTI_OP)
            rewards, chosen, votes = [], {k: [] for k in scorers}, []
            for start in range(0, len(episodes), args.chunk):
                part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
                feats, det, sam, det_a, sam_a = pool(env, actor, std_head, decoder, decode_sample, part, SEED_DOMAIN + (1 << 24) + start, latent_policy, device)
                reward = torch.cat([det[:, None], sam], 1)
                rewards.append(reward.cpu())
                for k, score in scorers.items():
                    chosen[k].append(score(stack(feats[k]).float()).cpu())
                grouped = [[det_a[p]] + sam_a[p * SAMPLES:(p + 1) * SAMPLES] for p in range(len(det_a))]
                votes.append(reward.cpu()[torch.arange(len(grouped)), torch.tensor([majority(g) for g in grouped])])
            reward = torch.cat(rewards).numpy()
            det = reward[:, 0]
            vote = torch.cat(votes).numpy()
            report = {"prompts": len(det), "det": float(det.mean()), "det_multi": float(det[multi].mean()),
                      "any_of_17": float(reward.max(1).mean()), "any_multi": float(reward.max(1)[multi].mean()),
                      "sample_mean": float(reward[:, 1:].mean()), "majority": float(vote.mean()),
                      "majority_minus_det": paired(vote, det, rng), "selectors": {}}
            scores = {k: torch.cat(v) for k, v in chosen.items()}
            full = torch.from_numpy(reward)
            arms = {k: selected(v, full).numpy() for k, v in scores.items()}
            for k, r in arms.items():
                report["selectors"][k] = {"accuracy": float(r.mean()), "minus_det": paired(r, det, rng),
                                          "multi_minus_det": paired(r[multi], det[multi], rng),
                                          "by_samples": {n: {"minus_det": paired(picked := selected(scores[k][:, :n + 1], full[:, :n + 1]).numpy(), det, rng),
                                                             "multi_minus_det": paired(picked[multi], det[multi], rng)}
                                                         for n in CANDIDATE_COUNTS},
                                          "modules": {m: float(r[modules == m].mean() - det[modules == m].mean()) for m in sorted(set(modules))}}
            report["model_minus_surface"] = paired(arms["model"], arms["surface"], rng)
            report["model_minus_surface_multi"] = paired(arms["model"][multi], arms["surface"][multi], rng)
            summary[split] = report
            np.savez_compressed(args.out / f"select_{split}.npz", reward=reward, modules=modules,
                                **arms, **{f"score_{k}": v.numpy() for k, v in scores.items()})
            print(split, json.dumps({k: report[k] for k in ("det", "any_of_17", "majority")}),
                  {k: round(v["accuracy"], 4) for k, v in report["selectors"].items()}, flush=True)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

        cost_prompts = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0)
        cost_prompts = cost_prompts.select(np.linspace(0, len(cost_prompts) - 1, COST_PROMPTS).astype(int))
        summary["cost"] = {"think0": rollout_costs(env, actor, std_head, decoder, decode_sample, cost_prompts, device)}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("cost", json.dumps(summary["cost"]), flush=True)

        # Archive: same panel and donors as think_interface_probe.
        episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0)
        foreign = donors(np.array(episodes.modules))
        k0_answers, misses = [], []
        for start in range(0, len(episodes), 1024):
            part = episodes.select(np.arange(start, min(start + 1024, len(episodes))))
            ro = episode_rollout(actor, decoder, part, slots=corpus.slots, max_answer=pre.env.max_answer)
            misses.append(ro.rewards.cpu() < 0.5)
            k0_answers += [set(row[v].tolist()) for row, v in zip(ro.tokens.cpu(), ro.valid.cpu())]
        misses = torch.cat(misses).numpy()
        prompt_tokens = [set(map(int, episodes.prompt(i, 0))) for i in range(len(episodes))]
        gold = [set(map(int, episodes.answer_ids[i])) for i in range(len(episodes))]
        keep = [gold[i] - prompt_tokens[i] - k0_answers[i] for i in range(len(gold))]
        keep_donor = [gold[foreign[i]] - prompt_tokens[i] - k0_answers[i] for i in range(len(gold))]
        summary["archive"] = {"misses": float(misses.mean()), "rows_with_new_gold_token": float(np.mean([bool(s) for s in keep])),
                              "rows_with_new_gold_token_on_miss": float(np.mean([bool(keep[i]) for i in np.flatnonzero(misses)])), "streams": {}}
        think_env = TextEnv(corpus, pre.env.max_answer, think=args.think_slots, think_positions=args.positions)
        streams = [("think0_writer", args.think0)] + [c.split("=", 1) for c in args.archive]
        for label, path in streams:
            w_actor, w_std, w_decoder, _, w_sample, *_ = policy_at(pre, label, path, args, device)
            summary["cost"][f"think{args.think_slots}_{label}"] = rollout_costs(think_env, w_actor, w_std, w_decoder, w_sample, cost_prompts, device)
            tokens = []
            for start in range(0, len(episodes), 1024):
                part = episodes.select(np.arange(start, min(start + 1024, len(episodes))))
                ro = think_env.rollout(w_actor, w_decoder, part)
                cols = think_columns(ro.prompt_latents.shape[1], ro.think)
                tokens.append(w_decoder(ro.prompt_latents[:, cols].float()).argmax(-1).cpu())
            tokens = torch.cat(tokens).numpy()
            own_raw, other_raw = archive(tokens, gold), archive(tokens, [gold[i] for i in foreign])
            own, other = archive(tokens, keep), archive(tokens, keep_donor)
            np.savez_compressed(args.out / f"archive_{label}.npz", tokens=tokens, misses=misses, own=own, other=other, own_raw=own_raw)
            m = misses
            summary["archive"]["streams"][label] = {
                "raw_own_minus_foreign_slots2_6": paired(own_raw[:, 2:7].mean(1), other_raw[:, 2:7].mean(1), rng),
                "miss_own_per_slot": own[m].mean(0).tolist(), "miss_foreign_per_slot": other[m].mean(0).tolist(),
                "miss_slots2_6_any_own": float(own[m][:, 2:7].any(1).mean()), "miss_slots2_6_any_foreign": float(other[m][:, 2:7].any(1).mean()),
                "miss_any_slot_own": float(own[m].any(1).mean()), "miss_any_slot_foreign": float(other[m].any(1).mean()),
                "miss_any_slot_own_minus_foreign": paired(own[m].any(1), other[m].any(1), rng)}
            print(label, json.dumps({k: v for k, v in summary["archive"]["streams"][label].items() if "per_slot" not in k}), flush=True)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
