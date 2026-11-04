#!/usr/bin/env python3
"""Evaluate critic estimators and actor pullbacks on an immutable saved bank.

No sampling, rollouts, optimizer, or parameter updates occur. All reward/noise
observations come from the completed frozen diagnostic bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn

from postraining.latent_jepa.critic import CODECS, Critic
from postraining.latent_jepa.env import load_pretrained
from postraining.latent_jepa.frozen_diagnostic import FrozenEngine, critic_precision, state_digest, tensor_digest
import postraining.latent_jepa.frozen_diagnostic as diagnostic_source
from postraining.latent_jepa.gate import load_grader
from postraining.latent_jepa.model import padded_layout
from postraining.latent_jepa.runs import load_parent, main_checkout, sha256_file, source_hashes
from postraining.latent_jepa.frozen_paths import recorded_path


ESTIMATORS = ("score_loo", "pathwise", "hybrid_loo")
COHORTS = ("all", "structurally_irrecoverable", "independent_unreached_recoverable")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def leave_one_out(values):
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("leave-one-out baseline requires at least two scalar samples")
    return (values.sum() - values) / (len(values)-1)


def estimator_vectors(eps, reward, probability, derivative, scale):
    """Detached fixed-history Gaussian mean-gradient estimates, coefficient one."""
    if scale <= 0 or eps.ndim != 2 or derivative.shape != eps.shape:
        raise ValueError("invalid Gaussian estimator shapes/scale")
    eps, reward, probability, derivative = (x.detach().double() for x in (eps, reward, probability, derivative))
    if reward.shape != probability.shape or reward.shape != (len(eps),):
        raise ValueError("one observed reward/probability is required per action")
    score = eps / scale
    residual = reward - probability
    return {"score_loo": score * (reward - leave_one_out(reward))[:, None],
            "pathwise": derivative,
            "hybrid_loo": derivative + score * (residual - leave_one_out(residual))[:, None]}


def vector_summary(values):
    mean = values.mean(0)
    centered = values - mean
    dispersion = centered.square().sum() / (len(values)-1)
    return {"mean": mean.cpu().tolist(), "mean_norm_squared": float(mean.square().sum()),
            "per_action_dispersion_trace": float(dispersion),
            "actions": len(values)}


def cohort_membership(prefix):
    return {"all": True, "structurally_irrecoverable": not prefix["recoverable"],
            "independent_unreached_recoverable": bool(prefix["recoverable"])
            and not any(prefix["selection_mean_gold"])}


def pack_histories(histories, masks, max_len):
    """Strip historical padding, then left-pad one fixed actor batch."""
    real = [history[0, valid[0]] for history, valid in zip(histories, masks)]
    if not real or any(not 0 < len(value) < max_len for value in real):
        raise ValueError("actor histories must leave room for the current action")
    width, dim = max(map(len, real)), real[0].shape[-1]
    packed = real[0].new_zeros(len(real), width, dim)
    valid = torch.zeros(len(real), width, dtype=torch.bool, device=packed.device)
    for row, history in enumerate(real):
        packed[row, -len(history):] = history
        valid[row, -len(history):] = True
    return packed, valid


def actor_objective(current_means, gradients, membership):
    weights = membership.to(current_means.dtype)
    if not bool(weights.any()):
        raise ValueError("empty actor pullback cohort")
    return (current_means * gradients.detach().to(current_means.dtype) * weights[:, None]).sum() / weights.sum()


class ActorCurrent(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, history, valid):
        positions, mask = padded_layout(valid, self.actor.cfg.max_len)
        return self.actor.predict(history, positions=positions, mask=mask, track=False)[0][:, -1].float()


def cosine(left, right):
    left, right = left.double(), right.double()
    denominator = float(left.norm() * right.norm())
    return float(left @ right) / denominator if denominator > 0 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args(argv)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol SHA mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol["schema"] != "latent_jepa_bank_gradients/v1":
        raise SystemExit("unknown protocol schema")
    if protocol["precision"] != "actor_fp32_ieee_critic_fp32_ieee":
        raise SystemExit("bank gradients require IEEE float32")
    if tuple(protocol["estimators"]) != ESTIMATORS or tuple(protocol["cohorts"]) != COHORTS:
        raise SystemExit("predeclared estimator/cohort mismatch")
    if protocol["training"] != {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
                                "training_data_passes": 0, "learned_v": False, "optimizer": None}:
        raise SystemExit("training is forbidden")
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    snapshot = snapshot / "snapshot.json" if snapshot.is_dir() else snapshot
    if sha256_file(snapshot) != protocol["source_snapshot"]["manifest_sha256"]:
        raise SystemExit("source snapshot manifest changed")
    for relative, digest in json.loads(snapshot.read_text())["sha256"].items():
        if sha256_file(snapshot.parent / relative) != digest:
            raise SystemExit(f"source snapshot changed: {relative}")
    started = time.monotonic()
    def budget():
        if time.monotonic() - started > protocol["protocol_seconds"]:
            raise RuntimeError("bounded saved-bank evaluation exceeded its time budget")
    input_run = Path(protocol["input_run"])
    completion_path = input_run / "completion.json"
    if sha256_file(completion_path) != protocol["input_completion_sha256"]:
        raise SystemExit("input completion SHA mismatch")
    completion = json.loads(completion_path.read_text())
    if completion["status"] != "complete" or completion["optimizer_updates"] != 0:
        raise SystemExit("input bank is incomplete or admits updates")
    for relative, digest in completion["artifacts"].items():
        if sha256_file(input_run / relative) != digest:
            raise SystemExit(f"input bank artifact changed: {relative}")
    input_manifest = json.loads((input_run / "manifest.json").read_text())
    if sha256_file(Path(diagnostic_source.__file__)) != input_manifest["sources"]["frozen_diagnostic.py"]:
        raise SystemExit("validated frozen engine changed from saved bank")
    prefixes = jsonl(input_run / "prefixes.jsonl")
    baseline = {row["prefix_id"]: row for row in jsonl(input_run / "records.jsonl")
                if row["family"] == "mean" and row["direction"] == "baseline"}
    if len(prefixes) != len(baseline) or len(prefixes) != completion["prefix_count"]:
        raise SystemExit("saved prefix/baseline population mismatch")
    directory = Path(protocol["output_dir"]).resolve()
    if not directory.is_relative_to((main_checkout()/"postraining/runs").resolve()) or directory.exists():
        raise SystemExit("output must be a fresh canonical run directory")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is mandatory; no CPU model fallback")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._dynamo.config.suppress_errors = False
    device = torch.device("cuda")
    pretrained = load_pretrained(Path(protocol["pretrain"]), device, arm="latent")
    saved, critic_sha = load_parent(Path(protocol["critic"]))
    if pretrained.digest != protocol["pretrain_sha256"] or critic_sha != protocol["critic_sha256"]:
        raise SystemExit("parent checkpoint SHA mismatch")
    if input_manifest["parents"] != {"pretrain": pretrained.digest, "critic": critic_sha}:
        raise SystemExit("saved-bank parent lineage mismatch")
    actor, env = pretrained.model.eval().requires_grad_(False), pretrained.env
    decoder, decoder_parent = load_grader(None, actor, device)
    if saved["contract"]["parents"] != {"pretrain": pretrained.digest, "decoder": decoder_parent}:
        raise SystemExit("critic decoder lineage mismatch")
    critic = Critic(actor.cfg, saved["hidden"], CODECS[saved["codec"]]).to(device)
    critic.load_state_dict(saved["critic"])
    critic.eval().requires_grad_(False)
    before = {name: state_digest(module) for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))}
    engine = FrozenEngine(actor, decoder, critic, env, protocol["scale"], protocol["max_batch_rows"])
    directory.mkdir()
    (directory/"source").mkdir()
    shutil.copy2(args.protocol, directory/"protocol.json")
    shutil.copy2(__file__, directory/"source"/Path(__file__).name)
    manifest = {"schema": protocol["schema"], "protocol": protocol, "protocol_sha256": args.protocol_sha256,
                "parents": input_manifest["parents"], "sources": source_hashes(),
                "script_sha256": sha256_file(Path(__file__)), "input_completion_sha256": protocol["input_completion_sha256"],
                "torch": torch.__version__, "device": torch.cuda.get_device_name()}
    write_json(directory/"manifest.json", manifest)
    histories, valid_masks, centers = [], [], []
    per_prefix, tensors = [], {}
    with open(directory/"prefixes.jsonl", "w") as stream:
        for prefix in prefixes:
            budget()
            bank = torch.load(input_run/prefix["bank_path"], map_location="cpu", weights_only=False)
            history, valid = bank["history"].to(device), bank["history_valid"].to(device)
            t = prefix["t"]
            state = {"history": history, "valid": valid, "t": t,
                     "prompt_length": int(valid.sum())-t, "mean": bank["mean"].to(device)}
            positions, mask = padded_layout(valid, actor.cfg.max_len)
            caches = [{} for _ in critic.trunk.blocks]
            with critic_precision(), torch.enable_grad():
                features = engine.critic_step(history.detach().requires_grad_(True), caches, positions, mask)
            del features
            state["critic_caches"] = [{k: value.detach() for k, value in cache.items()} for cache in caches]
            eps = bank["measurement"][:, t].to(device)
            if len(eps) != protocol["measurement_continuations"]:
                raise RuntimeError("saved action count differs from protocol")
            actions = state["mean"][None] + protocol["scale"]*eps
            targets = env.encode([prefix["gold"], prefix["wrong"] if prefix["wrong"] is not None else prefix["gold"]], device)
            probability, logp, derivatives = engine.query(state, actions, targets, gradients=True)
            observed = baseline[prefix["prefix_id"]]
            expected_logp = torch.tensor(observed["logp_gold"], device=device)
            error = float((logp[:, 0]-expected_logp).abs().max())
            if error > protocol["baseline_logp_atol"]:
                raise RuntimeError(f"saved critic baseline replay failed: {prefix['prefix_id']} error={error}")
            reward = torch.tensor(observed["outcomes_gold"], device=device, dtype=torch.float32)
            membership = cohort_membership(prefix)
            if membership["structurally_irrecoverable"] and bool(reward.any()):
                raise RuntimeError("structurally impossible gold event has a positive saved reward")
            estimates = estimator_vectors(eps, reward, probability[:, 0], derivatives[0], protocol["scale"])
            row = {"prefix_id": prefix["prefix_id"], "prompt": prefix["prompt"], "role": prefix["role"], "t": t,
                   "cohorts": membership, "critic_replay_max_logp_error": error,
                   "estimators": {name: vector_summary(value) for name, value in estimates.items()},
                   "input_bank_sha256": prefix["bank_sha256"], "measurement_bank_sha256": prefix["measurement_bank_sha256"]}
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            per_prefix.append(row)
            tensors[prefix["prefix_id"]] = {"eps": eps.cpu(), "reward": reward.cpu(), "q": probability[:, 0].cpu(),
                                             "dq": derivatives[0].cpu(), "estimates": {k: v.cpu() for k, v in estimates.items()}}
            histories.append(bank["history"])
            valid_masks.append(bank["history_valid"])
            centers.append(bank["mean"])
    torch.save(tensors, directory/"action_estimators.pt")
    budget()
    groups = {name: getattr(actor, name) for name in ("predictor_in", "predictor", "mu_proj")}
    for module in groups.values():
        module.requires_grad_(True)
    parameters = [value for value in actor.parameters() if value.requires_grad]
    packed, valid = pack_histories(histories, valid_masks, actor.cfg.max_len)
    packed, valid = packed.to(device), valid.to(device)
    centers = torch.stack(centers).to(device)
    compiled = torch.compile(ActorCurrent(actor).eval(), fullgraph=True, dynamic=False)
    means = {name: torch.tensor([row["estimators"][name]["mean"] for row in per_prefix], device=device)
             for name in ESTIMATORS}
    pullbacks, vectors, first_output = {}, {}, None
    counts = {cohort: sum(row["cohorts"][cohort] for row in per_prefix) for cohort in COHORTS}
    if "expected_counts" in protocol and counts != protocol["expected_counts"]:
        raise RuntimeError(f"predeclared cohort counts differ: {counts}")
    for cohort in COHORTS:
        pullbacks[cohort], vectors[cohort] = {}, {}
        membership = torch.tensor([row["cohorts"][cohort] for row in per_prefix], device=device)
        for estimator in ESTIMATORS:
            budget()
            with critic_precision(), torch.enable_grad():
                output = compiled(packed, valid)
                detached = output.detach().clone()
                if first_output is None:
                    first_output = detached
                elif not torch.equal(first_output, detached):
                    raise RuntimeError("fixed actor forward changed between pullback estimators")
                objective = actor_objective(output, means[estimator], membership)
                gradient = torch.autograd.grad(objective, parameters, retain_graph=False, allow_unused=False)
            flat = torch.cat([value.detach().flatten().double().cpu() for value in gradient])
            if not bool(flat.isfinite().all()):
                raise RuntimeError("nonfinite actor pullback")
            vectors[cohort][estimator] = flat
            pullbacks[cohort][estimator] = {"norm": float(flat.norm()), "norm_squared": float(flat.square().sum()),
                                           "sha256": tensor_digest(flat), "prefixes": counts[cohort]}
            print(f"actor_pullback {cohort}/{estimator} norm={float(flat.norm()):.6g}", flush=True)
    torch.save(vectors, directory/"actor_pullbacks.pt")
    cosines = {cohort: {f"{left}__{right}": cosine(vectors[cohort][left], vectors[cohort][right])
                       for i, left in enumerate(ESTIMATORS) for right in ESTIMATORS[i+1:]}
               for cohort in COHORTS}
    drift = (first_output-centers).double().norm(dim=-1)
    summary = {"counts": counts, "actor_pullbacks": pullbacks, "actor_cosines": cosines,
               "actor_cohort_weighting": "equal fixed-prefix weights; divide by cohort prefix count",
               "actor_forward_repeated_exactly": True,
               "actor_mu_replay_drift": {"mean_norm": float(drift.mean()), "max_norm": float(drift.max()),
                                         "per_prefix_norms": drift.cpu().tolist()},
               "maximum_critic_replay_logp_error": max(r["critic_replay_max_logp_error"] for r in per_prefix),
               "limits": ["Fixed saved actions/rewards; no new rollout or model update.",
                          "One measurement bank; impossible-state true gradient is zero, other true gradients are unknown.",
                          "Leave-one-out action estimates are coupled; per-action dispersion is descriptive, not variance of the mean or a standard error.",
                          "Actor Jacobian uses IEEE FP32 batched replay; saved centers used TF32 and drift is recorded."]}
    write_json(directory/"summary.json", summary)
    after = {name: state_digest(module) for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))}
    if before != after or any(p.grad is not None for module in (actor, critic, decoder) for p in module.parameters()):
        raise RuntimeError("model values or parameter grad buffers changed")
    budget()
    artifacts = {str(path.relative_to(directory)): sha256_file(path) for path in directory.rglob("*") if path.is_file()}
    write_json(directory/"completion.json", {"status": "complete", "optimizer_updates": 0,
               "model_before": before, "model_after": after, "artifacts": artifacts,
               "prefix_count": len(prefixes), "elapsed_seconds": time.monotonic()-started})
    print(directory/"completion.json", flush=True)


if __name__ == "__main__":
    main()
