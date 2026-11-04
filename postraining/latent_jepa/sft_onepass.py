"""Exactly one supervised pass over a declared subset of eligible math episodes.

A subset epoch is NOT an epoch over the full source corpus. Selection and order
are independent of model arm/interface and never depend on held-out rewards.
Only answer CE is optimized, once per example; evaluation forwards have no
backward/update. This entry point intentionally refuses existing output paths.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .env import TextEnv, load_pretrained
from .model import PrototypeDecoder, padded_layout
from .runs import Run, main_checkout
from .text import episode_rollout, token_episode_rollout


def normalize_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFC", question).split())


def question_id(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode()).hexdigest()


def digest_ids(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


@dataclass
class Plan:
    indices: list[int]
    ids: list[str]
    counts: dict
    seed: int
    prefix: int | None = None

    def contract(self):
        out = {"rule": "TextEnv eligible pool; remove normalized-question overlap with ALL dev/sealed; "
                       "deduplicate normalized questions; exclude conflicting-answer questions; "
                       "select lowest SHA256(seed:question_id), shuffle without replacement",
               "identity": "sha256(NFC question with collapsed whitespace); independent of module/answer",
               "counts": self.counts, "seed": self.seed,
               "dataset_sha256": digest_ids(sorted(self.ids)), "order_sha256": digest_ids(self.ids)}
        if self.prefix is not None:
            out["prefix"] = {"rule": "the first `size` entries are the size-subset plan in its order; the rest "
                                     "continue the SHA256(seed:question_id) ranking, shuffled by "
                                     "default_rng([seed, 1])",
                             "size": self.prefix, "order_sha256": digest_ids(self.ids[:self.prefix])}
        return out


def make_plan(train, heldout, *, subset: int | None, seed: int, prefix: int | None = None) -> Plan:
    """Pure metadata planning. Call on the queue for real multi-million-row
    corpora. ``subset`` None: every eligible question (a full pass).
    ``prefix``: the plan's first ``prefix`` entries are exactly the
    ``prefix``-subset plan, in its order (a plan extending an earlier,
    shorter one); the remaining selected questions follow it, shuffled on
    a stream of their own."""
    if subset is not None and subset <= 0:
        raise ValueError("subset must be positive")
    forbidden = {question_id(q) for split in heldout for q in split.questions}
    unique: dict[str, tuple[int, str]] = {}
    conflicts = set()
    counts = Counter(eligible_input=len(train), heldout_unique_questions=len(forbidden),
                     excluded_heldout_overlap=0, duplicate_question_rows=0)
    for i, (q, answer) in enumerate(zip(train.questions, train.answers)):
        identity = question_id(q)
        if identity in forbidden:
            counts["excluded_heldout_overlap"] += 1
        elif identity in unique:
            counts["duplicate_question_rows"] += 1
            if unique[identity][1] != answer:
                conflicts.add(identity)
        else:
            unique[identity] = (i, answer)
    for identity in conflicts:
        del unique[identity]
    counts["conflicting_answer_questions"] = len(conflicts)
    counts["eligible_unique_disjoint"] = len(unique)
    subset = len(unique) if subset is None else subset
    if subset > len(unique):
        raise ValueError(f"requested subset {subset} exceeds {len(unique)} eligible unique disjoint questions")
    if prefix is not None and not 0 < prefix <= subset:
        raise ValueError("the prefix plan must be a nonempty part of the plan")
    ranked = sorted(unique, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest())[:subset]
    head = subset if prefix is None else prefix
    selected = ranked[:head]
    order = np.random.default_rng(seed).permutation(len(selected))
    ids = [selected[int(i)] for i in order]
    if prefix is not None:
        rest = ranked[head:]
        ids += [rest[int(i)] for i in np.random.default_rng([seed, 1]).permutation(len(rest))]
    counts["selected_subset"] = len(ids)
    counts["eligible_not_selected"] = len(unique) - len(ids)
    assert len(ids) == len(set(ids)) and not set(ids) & forbidden
    return Plan([unique[k][0] for k in ids], ids, dict(counts), seed, prefix)


def source_eligibility_counts(env):
    """Sequential exclusions defining TextEnv.train, without touching model tensors."""
    source = env.corpus.splits["train"]
    keep = source.gradable.copy()
    out = {"source_train_rows": len(source), "excluded_ungradable": int((~keep).sum())}
    indices = np.flatnonzero(keep)
    fits_bytes = np.fromiter((len(source.answers[int(i)].encode("utf-8")) <= env.codec.length
                            for i in indices), dtype=bool, count=len(indices))
    rejected = indices[~fits_bytes]
    out["excluded_codec_bytes"] = len(rejected)
    keep[rejected] = False
    rejected_mask = keep & (source.answer_ids.lengths + 1 > env.max_answer)
    out["excluded_answer_token_budget"] = int(rejected_mask.sum())
    keep[rejected_mask] = False
    rejected_mask = keep & (source.lengths(env.corpus.slots) > env.corpus.seq_len)
    out["excluded_sequence_length"] = int(rejected_mask.sum())
    keep[rejected_mask] = False
    out["eligible_before_dedup"] = int(keep.sum())
    if out["eligible_before_dedup"] != len(env.train):
        raise RuntimeError("source eligibility accounting does not reproduce TextEnv.train")
    return out


def batch_ranges(size: int, batch: int, max_updates: int):
    if size <= 0 or batch <= 0 or max_updates <= 0:
        raise ValueError("size, batch and max_updates must be positive")
    steps = math.ceil(size / batch)
    if steps > max_updates:
        raise ValueError(f"one pass needs {steps} updates; cap {max_updates} would truncate the dataset")
    return [(i, min(size, i + batch)) for i in range(0, size, batch)]


class Exposure:
    """An optimizer-exposure ledger: an example cannot be updated twice."""
    def __init__(self, ids):
        self.expected = list(ids)
        if len(set(ids)) != len(ids):
            raise ValueError("dataset has duplicate IDs")
        self.cursor = 0
        self.steps = 0

    def accept(self, ids):
        ids = list(ids)
        if not ids or ids != self.expected[self.cursor:self.cursor + len(ids)]:
            raise ValueError("optimizer exposure is repeated, reordered, or outside the declared dataset")
        self.cursor += len(ids)
        self.steps += 1

    def finish(self):
        if self.cursor != len(self.expected):
            raise ValueError(f"incomplete pass: {self.cursor}/{len(self.expected)}")
        return {"dataset_examples": len(self.expected), "optimizer_example_exposures": self.cursor,
                "unique_optimizer_examples": self.cursor, "duplicate_optimizer_exposures": 0,
                "optimizer_updates": self.steps, "dataset_passes": 1}


def gold_batch(episodes, slots: int, max_len: int, device):
    """Right-pad complete episodes; independent prompt/answer maxima never add."""
    tokens = np.full((len(episodes), max_len), episodes.vocab.pad, dtype=np.int64)
    valid = np.zeros_like(tokens, dtype=bool)
    targets = np.zeros((len(episodes), max_len - 1), dtype=bool)
    for i in range(len(episodes)):
        prompt = episodes.prompt(i, slots)
        answer = [*map(int, episodes.answer_ids[i]), episodes.vocab.end_answer]
        seq = prompt + answer
        if not prompt or len(seq) > max_len:
            raise ValueError(f"episode {i} length {len(seq)} exceeds {max_len}")
        tokens[i, :len(seq)] = seq
        valid[i, :len(seq)] = True
        targets[i, len(prompt) - 1:len(seq) - 1] = True
    return tuple(torch.from_numpy(x).to(device) for x in (tokens, valid, targets))


class GoldPolicy(nn.Module):
    """Differentiable teacher-forced softmax, including the current readout.

    The latent rollout uses hard decoding, so this softmax is a training
    diagnostic rather than the induced Gaussian/argmax token distribution.
    """
    def __init__(self, actor, arm: str):
        super().__init__()
        self.actor, self.arm = actor, arm
        if arm == "latent":
            if actor.cfg.anchor != "prototype":
                raise ValueError("one-pass comparison currently requires prototype checkpoints")
            self.decoder = PrototypeDecoder(actor.prototypes).eval()
            assert self.decoder.prototypes is actor.prototypes
        else:
            self.decoder = None

    def forward(self, tokens, valid):
        width = self.actor.cfg.max_len if self.arm == "latent" else self.actor.body.pos.shape[0]
        positions, mask = padded_layout(valid[:, :-1], width)
        if self.arm == "latent":
            # Never no_grad or detached: unfrozen encoder gets the true CE gradient.
            e = self.actor.encode(tokens[:, :-1], valid[:, :-1])
            mu = self.actor.predict(e, positions=positions, mask=mask, track=False)[0]
            return self.decoder(mu).float()
        return self.actor(tokens[:, :-1], positions=positions, mask=mask).float()


def configure_trainable(actor, arm: str, interface: str):
    actor.eval().requires_grad_(False)
    names = (("predictor_in", "predictor", "mu_proj") if arm == "latent" else ("body",))
    if interface == "unfrozen":
        names += (("embed", "encoder", "encoder_proj", "prototypes") if arm == "latent" else ("embed",))
    for name in names:
        value = getattr(actor, name)
        value.requires_grad_(True)
    params = [p for p in actor.parameters() if p.requires_grad]
    assert len(params) == len({id(p) for p in params})
    return names, params


def group_parameters(actor, names):
    return {name: ([getattr(actor, name)] if isinstance(getattr(actor, name), nn.Parameter)
                   else list(getattr(actor, name).parameters())) for name in names}


def ce_loss(logits, tokens, targets):
    ce = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")
    return (ce * targets).sum() / targets.sum()


def output_kl(old_logits, new_logits, targets):
    old, new = old_logits.log_softmax(-1), new_logits.log_softmax(-1)
    kl = (old.exp() * (old - new)).sum(-1)
    return (kl * targets).sum() / targets.sum()


class CompiledRolloutActor:
    """Use the existing cached rollout with compiled neural forwards."""
    def __init__(self, actor, arm):
        self._actor, self.arm = actor, arm
        self.training = False
        # Dynamic key lengths and batch size avoid one graph per answer length.
        if arm == "latent":
            self.encode = torch.compile(actor.encode, fullgraph=True, dynamic=True)
            self.predict = torch.compile(actor.predict, fullgraph=True, dynamic=True)
        else:
            self._forward = torch.compile(actor.forward, fullgraph=True, dynamic=True)

    def __getattr__(self, key):
        return getattr(self._actor, key)

    def __call__(self, *args, **kwargs):
        return self._forward(*args, **kwargs)


@torch.no_grad()
def evaluate(policy, rollout_actor, env, episodes, run, step, batch, save_outcomes=False, compiled_gold=None):
    rows = []
    bottleneck_rewards = []
    dev_ce_sum, dev_targets = 0.0, 0
    for start in range(0, len(episodes), batch):
        part = episodes.select(np.arange(start, min(start + batch, len(episodes))))
        # Autocast matches training and is held fixed in all experimental arms.
        with torch.autocast("cuda", torch.bfloat16):
            if policy.arm == "latent":
                ro = episode_rollout(rollout_actor, policy.decoder, part, slots=env.corpus.slots,
                                     max_answer=env.max_answer)
                if save_outcomes:
                    bottleneck = episode_rollout(rollout_actor, policy.decoder, part, slots=env.corpus.slots,
                                                 max_answer=env.max_answer, bottleneck=True)
                    bottleneck_rewards.extend(bottleneck.rewards.cpu().tolist())
            else:
                ro = token_episode_rollout(rollout_actor, part, slots=env.corpus.slots, max_answer=env.max_answer)
        if save_outcomes and compiled_gold is not None:
            width = policy.actor.cfg.max_len if policy.arm == "latent" else policy.actor.body.pos.shape[0]
            tokens, valid, targets = gold_batch(part, env.corpus.slots, width, next(policy.parameters()).device)
            with torch.autocast("cuda", torch.bfloat16):
                logits = compiled_gold(tokens, valid)
                count = int(targets.sum())
                dev_ce_sum += float(ce_loss(logits, tokens, targets)) * count
                dev_targets += count
        rewards = ro.rewards.cpu().tolist()
        for i in range(len(part)):
            rows.append({"id": question_id(part.questions[i]), "module": part.modules[i],
                         "question": part.questions[i], "target": part.answers[i],
                         "answer": ro.answers[i], "reward": float(rewards[i])})
    values = {"accuracy": sum(r["reward"] for r in rows) / len(rows), "prompts": len(rows)}
    if dev_targets:
        values["teacher_forced_answer_ce"] = dev_ce_sum / dev_targets
        values["teacher_forced_eval_tokens"] = dev_targets
        values["teacher_forced_eval_backward_passes"] = 0
    if bottleneck_rewards:
        values["bottleneck_accuracy"] = sum(bottleneck_rewards) / len(bottleneck_rewards)
        values["bottleneck_gap"] = values["bottleneck_accuracy"] - values["accuracy"]
        for row, reward in zip(rows, bottleneck_rewards):
            row["bottleneck_reward"] = float(reward)
    for module in sorted({r["module"] for r in rows}):
        chosen = [r["reward"] for r in rows if r["module"] == module]
        values[f"module/{module}"] = sum(chosen) / len(chosen)
    run.log(step, values, "bench_dev")
    if save_outcomes:
        path = run.dir / f"outcomes_dev_{step:04d}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"dev step={step} accuracy={values['accuracy']:.6f} n={len(rows)}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--arm", choices=("latent", "token"), required=True)
    parser.add_argument("--interface", choices=("frozen", "unfrozen"), required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-updates", type=int, required=True)
    parser.add_argument("--subset", type=int, default=64000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--dev-per-module", type=int, default=32)
    args = parser.parse_args(argv)
    if args.lr <= 0 or args.eval_every <= 0 or args.dev_per_module <= 0:
        parser.error("lr/eval-every/dev-per-module must be positive")
    batch_ranges(args.subset, args.batch, args.max_updates)
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("one-pass SFT requires CUDA; no CPU fallback")
    root = main_checkout() / "postraining" / "runs"
    directory = args.run_dir.resolve()
    if not directory.is_relative_to(root.resolve()):
        raise SystemExit(f"run directory must be inside canonical {root}")
    if directory.exists():
        raise SystemExit("one-pass SFT requires a fresh run directory; never replay/resume an old SFT job")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.suppress_errors = False
    device = torch.device("cuda")
    pre = load_pretrained(args.pretrain, device, arm=args.arm)
    if not isinstance(pre.env, TextEnv):
        raise SystemExit("one-pass SFT requires text episodes")
    env = pre.env
    eligibility = source_eligibility_counts(env)
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")],
                     subset=args.subset, seed=args.seed)
    plan.counts.update(eligibility)
    batches = batch_ranges(len(plan.ids), args.batch, args.max_updates)
    dev = env.dev.panel(args.dev_per_module, args.seed)
    if not len(dev):
        raise SystemExit("empty dev panel")
    assert not set(plan.ids) & {question_id(q) for q in dev.questions}
    contract = {"stage": "sft_onepass", "arm": args.arm, "interface": args.interface,
                "parents": {"pretrain": pre.digest}, "data": pre.contract["data"],
                "model": pre.contract["config" if args.arm == "latent" else "token"],
                "dataset": plan.contract(),
                "sft": {"loss": "answer-token CE only, including end_answer", "lr": args.lr,
                        "batch": args.batch, "max_updates": args.max_updates, "updates": len(batches),
                        "seed": args.seed, "optimizer": "AdamW; weight_decay=0; fused=True",
                        "passes": 1, "minibatch_replay": 0, "optimizer_retries": 0,
                        "precision": "bf16 autocast; CE and output KL fp32", "batchnorm": "eval; fixed statistics",
                        "gradient_scope": "teacher-forced full sequence; attached gold encoder and current decoder",
                        "eval_every": args.eval_every, "dev_per_module": args.dev_per_module,
                        "dev_ids_sha256": digest_ids([question_id(q) for q in dev.questions]),
                        "evaluation_policy": "deterministic mean latent / greedy token; same fixed eligible dev panel",
                        "softmax_kl_interpretation": "teacher-forced diagnostic only; no trust-region constraint; "
                            "latent uses prototype softmax, not induced argmax-Gaussian token distribution",
                        "sealed_evaluation": False, "selection": "fixed last update; no dev-based checkpoint selection"}}
    run = Run(directory, contract, directory / "tensorboard")
    with open(directory / "dataset_order.jsonl", "w") as f:
        for position, (index, identity) in enumerate(zip(plan.indices, plan.ids)):
            f.write(json.dumps({"position": position, "eligible_pool_index": index, "id": identity,
                                "module": env.train.modules[index], "answer_sha256": hashlib.sha256(
                                    env.train.answers[index].encode()).hexdigest()}) + "\n")
    actor = copy.deepcopy(pre.model)
    names, params = configure_trainable(actor, args.arm, args.interface)
    policy = GoldPolicy(actor, args.arm).eval()
    reference = GoldPolicy(pre.model.eval().requires_grad_(False), args.arm).eval()
    compiled = torch.compile(policy, fullgraph=True, dynamic=False)
    compiled_ref = torch.compile(reference, fullgraph=True, dynamic=False)
    rollout_actor = CompiledRolloutActor(actor, args.arm)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0, fused=True)
    groups = group_parameters(actor, names)
    max_len = actor.cfg.max_len if args.arm == "latent" else actor.body.pos.shape[0]
    ledger = Exposure(plan.ids)
    elapsed = 0.0
    answer_exposures = 0
    trainability = {"trainable_parameters": sum(p.numel() for p in params),
                    "frozen_parameters": sum(p.numel() for p in actor.parameters() if not p.requires_grad),
                    "groups": {name: sum(p.numel() for p in group) for name, group in groups.items()}}
    (directory / "trainability.json").write_text(json.dumps(trainability, indent=2))
    evaluate(policy, rollout_actor, env, dev, run, 0, args.batch, save_outcomes=True, compiled_gold=compiled)
    with open(directory / "optimizer_exposure.jsonl", "w") as journal:
        for step, (start, end) in enumerate(batches, 1):
            tick = time.perf_counter()
            episodes = env.train.select(plan.indices[start:end])
            tokens, valid, targets = gold_batch(episodes, env.corpus.slots, max_len, device)
            before = {name: [p.detach().clone() for p in group] for name, group in groups.items()} if step == 1 else None
            with torch.autocast("cuda", torch.bfloat16):
                logits = compiled(tokens, valid)
                loss = ce_loss(logits, tokens, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            audit_step = step == 1 or step % args.eval_every == 0 or step == len(batches)
            # One finite-check reduction/synchronization covers every true gradient.
            gradient_norms = torch._foreach_norm([p.grad for p in params if p.grad is not None])
            if not bool(torch.stack([loss.detach(), *gradient_norms]).isfinite().all()):
                raise RuntimeError(f"nonfinite loss/gradient at update {step}")
            grads = {}
            if audit_step:
                for name, group in groups.items():
                    present = [p.grad for p in group if p.grad is not None]
                    norm = float(torch.stack(list(torch._foreach_norm(present))).square().sum().sqrt()) if present else 0.0
                    grads[f"grad/{name}"] = norm
                if step == 1 and any(x <= 0 for x in grads.values()):
                    raise RuntimeError(f"expected every trainable module to receive real gradients: {grads}")
            opt.step()  # exactly one optimizer update, with no retries/epochs/replay
            ledger.accept(plan.ids[start:end])
            answer_targets = int(targets.sum())
            answer_exposures += answer_targets
            journal.write(json.dumps({"step": step, "start": start, "end": end, "count": end-start,
                                      "ids_sha256": digest_ids(plan.ids[start:end]), "optimizer_updates": 1,
                                      "backward_passes": 1, "answer_token_exposures": answer_targets}) + "\n")
            journal.flush()
            values = {"loss": float(loss.detach()), "examples": end, "batch_examples": end-start,
                      "answer_targets": answer_targets, **grads}
            if step == 1:
                values.update({f"update/{name}": float(torch.stack([(p.detach().float()-old.float()).square().sum()
                               for p, old in zip(groups[name], saved)]).sum().sqrt())
                               for name, saved in before.items()})
                if any(v <= 0 for k, v in values.items() if k.startswith("update/")):
                    raise RuntimeError(f"trainable module did not change: {values}")
            if step == 1 or step % args.eval_every == 0 or step == len(batches):
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    after = compiled(tokens, valid)
                    ref = compiled_ref(tokens, valid)
                    values["teacher_forced_softmax_kl_step"] = float(output_kl(logits.detach(), after, targets))
                    values["teacher_forced_softmax_kl_pretrained"] = float(output_kl(ref, after, targets))
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - tick
            values["train_seconds"] = elapsed
            run.log(step, values)
            if step % args.eval_every == 0 or step == len(batches):
                evaluate(policy, rollout_actor, env, dev, run, step, args.batch,
                         save_outcomes=step == len(batches), compiled_gold=compiled)
                print(f"train step={step}/{len(batches)} loss={values['loss']:.6f} seconds={elapsed:.1f}", flush=True)
    audit = {**ledger.finish(), "answer_token_optimizer_exposures": answer_exposures,
             "trainability": trainability}
    (directory / "exposure_audit.json").write_text(json.dumps({**audit, **plan.contract()}, indent=2))
    digest = run.save({"model": actor.state_dict(), "decoder": policy.decoder.state_dict() if policy.decoder else None,
                       "optimizer": opt.state_dict(), "step": ledger.steps, "exposure": audit,
                       "train_seconds": elapsed}, "final.pt")
    print(f"final.pt sha256 {digest}", flush=True)
    run.close()


if __name__ == "__main__":
    main()
