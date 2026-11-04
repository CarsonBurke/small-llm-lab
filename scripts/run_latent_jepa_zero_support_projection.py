#!/usr/bin/env python3
"""Fixed-bank gradient error on states whose gold return is identically zero.

Fresh critic values and derivatives share one forward. No model update, rollout,
new noise or new dataset pass occurs. Historical replay is descriptive only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from scripts.run_latent_jepa_bank_gradients import (
    ActorCurrent,
    ESTIMATORS,
    actor_objective,
    cosine,
    estimator_vectors,
    jsonl,
    pack_histories,
    vector_summary,
    write_json,
)
from scripts.diagnose_latent_jepa_saved_replay import (
    compiler_cache_root,
    compiler_config,
    copy_compiled_sources,
    query_boundary,
    query_inputs,
    reconstruct_origin,
    tensor_metadata,
)
from postraining.latent_jepa.critic import CODECS, Critic
from postraining.latent_jepa.env import load_pretrained
from postraining.latent_jepa.frozen_diagnostic import (
    FrozenEngine,
    critic_precision,
    pad_rows,
    state_digest,
    tensor_digest,
)
import postraining.latent_jepa.frozen_diagnostic as diagnostic_source
from postraining.latent_jepa.gate import load_grader
from postraining.latent_jepa.model import padded_layout
from postraining.latent_jepa.runs import (
    load_parent,
    main_checkout,
    sha256_file,
    source_hashes,
)
from postraining.latent_jepa.frozen_paths import recorded_path


def certify_zero_support(prefix, bank, env):
    """Certify impossibility from fixed bytes/special tokens, independent of q."""
    past = bank["past_tokens"]
    reason = env.target_reason(prefix["gold"], past, prefix["remaining_answer_steps"])
    if (
        prefix["recoverable"]
        or reason != prefix["gold_support_reason"]
        or env.vocab.end_answer in past
    ):
        raise RuntimeError(
            "fixed history does not certify the declared zero-return event"
        )
    actual = env.prefix_bytes(past)
    if reason == "incompatible_answer_prefix":
        if actual is None or prefix["gold"].encode("utf-8").startswith(actual):
            raise RuntimeError("fixed bytes do not exclude the exact gold answer")
    elif reason == "special_in_fixed_prefix":
        if actual is not None or env.vocab.decode(past) is not None:
            raise RuntimeError(
                "fixed special token does not exclude valid answer decoding"
            )
    else:
        raise RuntimeError("unsupported zero-support proof")
    if (None if actual is None else actual.hex()) != prefix["fixed_prefix_bytes_hex"]:
        raise RuntimeError("saved fixed-prefix bytes changed")
    return {
        "reason": reason,
        "fixed_prefix_bytes_hex": None if actual is None else actual.hex(),
        "past_tokens": past,
        "end_answer_in_past": False,
        "true_conditional_gradient": "exact_zero_any_future",
    }


def gradient_repeat(first, second, relative_bound=0.02, cosine_bound=0.99, tiny=1e-10):
    first, second = first.detach().double(), second.detach().double()
    n1, n2 = float(first.norm()), float(second.norm())
    error = float((first - second).norm())
    agreement = cosine(first.flatten(), second.flatten())
    relative = error / n1 if n1 else None
    zero_mismatch = (n1 == 0) != (n2 == 0)
    small = max(n1, n2) <= tiny
    passed = not zero_mismatch and (
        small
        or (
            relative is not None
            and relative <= relative_bound
            and agreement is not None
            and agreement >= cosine_bound
        )
    )
    return {
        "first_norm": n1,
        "second_norm": n2,
        "absolute_error": error,
        "relative_error": relative,
        "cosine": agreement,
        "both_tiny": small,
        "exact_zero_mismatch": zero_mismatch,
        "pass": passed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args(argv)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol changed")
    protocol = json.loads(args.protocol.read_text())
    expected_training = {
        "actor_updates": 0,
        "critic_updates": 0,
        "sft_updates": 0,
        "training_data_passes": 0,
        "learned_v": False,
        "optimizer": None,
    }
    if (
        protocol["schema"] != "latent_jepa_zero_support_projection/v1"
        or protocol["training"] != expected_training
    ):
        raise SystemExit("unrecognized or training-enabled protocol")
    if (
        protocol["precision"] != "actor_fp32_ieee_critic_fp32_ieee"
        or tuple(protocol["estimators"]) != ESTIMATORS
        or protocol["expected_prefix_count"] != 37
        or protocol["continuations"] != 64
        or protocol["scale"] != 0.05
        or protocol["max_batch_rows"] != 1024
        or protocol["historical_logp_atol"] != 1e-5
        or protocol["repeat_logp_atol"] != 1e-5
        or protocol["repeat_gradient_rtol"] != 0.02
        or protocol["repeat_gradient_cosine_min"] != 0.99
        or protocol["repeat_gradient_tiny"] != 1e-10
    ):
        raise SystemExit("predeclared estimand or numerical bounds differ")
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    snapshot = snapshot / "snapshot.json" if snapshot.is_dir() else snapshot
    if sha256_file(snapshot) != protocol["source_snapshot"]["manifest_sha256"]:
        raise SystemExit("source snapshot changed")
    for relative, digest in json.loads(snapshot.read_text())["sha256"].items():
        if sha256_file(snapshot.parent / relative) != digest:
            raise SystemExit(f"source changed: {relative}")
    started = time.monotonic()

    def budget():
        if time.monotonic() - started > protocol["protocol_seconds"]:
            raise RuntimeError("bounded zero-support evaluation expired")

    root = Path(protocol["input_run"])
    if sha256_file(root / "completion.json") != protocol["input_completion_sha256"]:
        raise SystemExit("input completion changed")
    completion = json.loads((root / "completion.json").read_text())
    if completion["status"] != "complete" or completion["optimizer_updates"] != 0:
        raise SystemExit("input bank incomplete")
    for relative, digest in completion["artifacts"].items():
        if sha256_file(root / relative) != digest:
            raise SystemExit(f"input artifact changed: {relative}")
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        sha256_file(Path(diagnostic_source.__file__))
        != manifest["sources"]["frozen_diagnostic.py"]
    ):
        raise SystemExit("validated frozen engine changed")
    all_prefixes = jsonl(root / "prefixes.jsonl")
    prefixes = [prefix for prefix in all_prefixes if not prefix["recoverable"]]
    if [p["prefix_id"] for p in prefixes] != protocol["prefix_ids"] or len(
        prefixes
    ) != 37:
        raise SystemExit("predeclared zero-support population changed")
    baseline = {
        r["prefix_id"]: r
        for r in jsonl(root / "records.jsonl")
        if r["family"] == "mean" and r["direction"] == "baseline"
    }
    if any(any(baseline[p["prefix_id"]]["outcomes_gold"]) for p in prefixes):
        raise SystemExit("zero-support state has a positive saved gold return")
    directory = Path(protocol["output_dir"]).resolve()
    cache_root = compiler_cache_root(directory)
    if cache_root != Path(protocol["compiler_cache_root"]).resolve():
        raise SystemExit("compiler cache environment differs")
    if directory.exists() or not directory.is_relative_to(
        (main_checkout() / "postraining/runs").resolve()
    ):
        raise SystemExit("output must be fresh and canonical")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA mandatory; no CPU model fallback")
    directory.mkdir()
    (directory / "tensors").mkdir()
    shutil.copy2(args.protocol, directory / "protocol.json")
    shutil.copy2(__file__, directory / Path(__file__).name)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._dynamo.config.suppress_errors = False
    device = torch.device("cuda")
    pre = load_pretrained(Path(protocol["pretrain"]), device, arm="latent")
    saved, critic_sha = load_parent(Path(protocol["critic"]))
    if (
        pre.digest != protocol["pretrain_sha256"]
        or critic_sha != protocol["critic_sha256"]
    ):
        raise SystemExit("checkpoint identity differs")
    actor, env = pre.model.eval().requires_grad_(False), pre.env
    write_json(
        directory / "vocabulary.json",
        {
            "contract": env.vocab.contract(),
            "size": env.vocab.size,
            "text_ids": env.vocab.text_ids,
            "end_answer": env.vocab.end_answer,
            "special_names": env.vocab.special_names,
            "text_piece_hex": [
                env.vocab.token_bytes(i).hex() for i in range(env.vocab.text_ids)
            ],
            "decode": "strict UTF-8; any id outside [0,text_ids) returns null",
        },
    )
    decoder, decoder_parent = load_grader(None, actor, device)
    if manifest["parents"] != {"pretrain": pre.digest, "critic": critic_sha} or saved[
        "contract"
    ]["parents"] != {"pretrain": pre.digest, "decoder": decoder_parent}:
        raise SystemExit("checkpoint lineage differs")
    critic = Critic(actor.cfg, saved["hidden"], CODECS[saved["codec"]]).to(device)
    critic.load_state_dict(saved["critic"])
    critic.eval().requires_grad_(False)
    before = {
        name: state_digest(module)
        for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))
    }
    if before != completion["model_before"]:
        raise RuntimeError("loaded model state differs from bank")
    engine = FrozenEngine(
        actor, decoder, critic, env, protocol["scale"], protocol["max_batch_rows"]
    )
    write_json(
        directory / "manifest.json",
        {
            "protocol": protocol,
            "protocol_sha256": args.protocol_sha256,
            "sources": source_hashes(),
            "script_sha256": sha256_file(Path(__file__)),
            "parents": manifest["parents"],
            "compiler_cache_root": str(cache_root),
            "compiler_config": compiler_config(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
        },
    )
    histories, valid_masks, centers, rows = [], [], [], []
    with open(directory / "prefixes.jsonl", "w") as stream:
        for index, prefix in enumerate(prefixes):
            budget()
            identity = prefix["prefix_id"]
            bank = torch.load(
                root / prefix["bank_path"], map_location="cpu", weights_only=False
            )
            proof = certify_zero_support(prefix, bank, env)
            history, valid = bank["history"].to(device), bank["history_valid"].to(
                device
            )
            state = {
                "history": history,
                "valid": valid,
                "t": prefix["t"],
                "prompt_length": int(valid.sum()) - prefix["t"],
            }
            positions, mask = padded_layout(valid, actor.cfg.max_len)
            caches = [{} for _ in critic.trunk.blocks]
            with critic_precision(), torch.enable_grad():
                features = engine.critic_step(
                    history.detach().requires_grad_(True), caches, positions, mask
                )
            del features
            state["critic_caches"] = [
                {k: v.detach() for k, v in cache.items()} for cache in caches
            ]
            current, eps = reconstruct_origin(
                bank, prefix, protocol["scale"], device, "full_then_slice"
            )
            if len(current) != protocol["continuations"]:
                raise RuntimeError("saved sample count differs")
            actions = pad_rows(
                torch.cat([current, current]), protocol["max_batch_rows"]
            )
            targets = env.encode(
                [
                    prefix["gold"],
                    prefix["wrong"] if prefix["wrong"] is not None else prefix["gold"],
                ],
                device,
            )
            expected = torch.tensor(
                [
                    prefix["gold_codec_symbols"],
                    (
                        prefix["wrong_codec_symbols"]
                        if prefix["wrong"] is not None
                        else prefix["gold_codec_symbols"]
                    ),
                ],
                device=device,
            )
            if not torch.equal(targets, expected):
                raise RuntimeError("target codec differs")
            if index == 0:
                write_json(
                    directory / "cached_full_parity.json",
                    engine.parity(state, current, targets),
                )
            pos, query_mask, _, _ = query_inputs(state, actions, targets)
            boundary_path = f"tensors/{identity}_boundary.pt"
            torch.save(
                {
                    "history": history,
                    "valid": valid,
                    "caches": state["critic_caches"],
                    "actions": actions,
                    "positions": pos,
                    "mask": query_mask,
                    "targets": targets,
                    "mean": bank["mean"],
                    "eps": eps,
                },
                directory / boundary_path,
            )
            logp, probability, dq = query_boundary(
                engine, state, actions, targets, 64, "gold_vjp"
            )
            repeat_logp, repeat_probability, repeat_dq = query_boundary(
                engine, state, actions, targets, 64, "gold_vjp"
            )
            repeat_error = float((logp - repeat_logp).abs().max())
            repeat_grad = gradient_repeat(dq, repeat_dq)
            reward = torch.tensor(
                baseline[identity]["outcomes_gold"], dtype=torch.float32, device=device
            )
            if bool(reward.any()):
                raise RuntimeError("zero-return control changed")
            estimates = estimator_vectors(
                eps, reward, probability[:64, 0], dq, protocol["scale"]
            )
            historical_error = float(
                (
                    logp[:64, 0]
                    - torch.tensor(baseline[identity]["logp_gold"], device=device)
                )
                .abs()
                .max()
            )
            tensor_path = f"tensors/{identity}_estimators.pt"
            torch.save(
                {
                    "q": probability[:64, 0],
                    "logp": logp,
                    "dq": dq,
                    "eps": eps,
                    "R": reward,
                    "estimates": estimates,
                    "repeat_logp": repeat_logp,
                    "repeat_q": repeat_probability[:64, 0],
                    "repeat_dq": repeat_dq,
                },
                directory / tensor_path,
            )
            row = {
                "prefix_id": identity,
                "prompt": prefix["prompt"],
                "role": prefix["role"],
                "t": prefix["t"],
                "proof": proof,
                "input_bank_sha256": prefix["bank_sha256"],
                "measurement_bank_sha256": prefix["measurement_bank_sha256"],
                "historical_max_logp_error": historical_error,
                "historical_replay_pass": historical_error <= 1e-5,
                "repeat_logp_max_error": repeat_error,
                "gradient_repeat": repeat_grad,
                "boundary_path": boundary_path,
                "tensor_path": tensor_path,
                "boundary_metadata": {
                    "actions": tensor_metadata(actions),
                    "positions": tensor_metadata(pos),
                    "mask": tensor_metadata(query_mask),
                    "targets": tensor_metadata(targets),
                },
                "estimators": {
                    name: vector_summary(value) for name, value in estimates.items()
                },
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if repeat_error > 1e-5 or not repeat_grad["pass"]:
                raise RuntimeError(f"fresh same-input replay failed: {identity}")
            if bool(estimates["score_loo"].any()):
                raise RuntimeError("finite-bank zero-return score control is nonzero")
            rows.append(row)
            histories.append(bank["history"])
            valid_masks.append(bank["history_valid"])
            centers.append(bank["mean"])
            print(
                f"{identity} repeat={repeat_error:.4g} historical={historical_error:.4g}",
                flush=True,
            )
    for name in ("predictor_in", "predictor", "mu_proj"):
        getattr(actor, name).requires_grad_(True)
    parameters = [value for value in actor.parameters() if value.requires_grad]
    packed, valid = pack_histories(histories, valid_masks, actor.cfg.max_len)
    packed, valid = packed.to(device), valid.to(device)
    compiled = torch.compile(ActorCurrent(actor).eval(), fullgraph=True, dynamic=False)
    vectors, pullbacks = {}, {}
    first_output = None
    membership = torch.ones(len(rows), device=device, dtype=torch.bool)
    for estimator in ESTIMATORS:
        budget()
        means = torch.tensor(
            [row["estimators"][estimator]["mean"] for row in rows], device=device
        )
        with critic_precision(), torch.enable_grad():
            output = compiled(packed, valid)
            detached = output.detach().clone()
            torch.save(detached, directory / f"actor_forward_{estimator}.pt")
            if first_output is None:
                first_output = detached
            elif not torch.equal(first_output, detached):
                raise RuntimeError("actor forward differs between estimators")
            objective = actor_objective(output, means, membership)
            gradient = torch.autograd.grad(
                objective, parameters, retain_graph=False, allow_unused=False
            )
        flat = torch.cat(
            [value.detach().flatten().double().cpu() for value in gradient]
        )
        if not bool(flat.isfinite().all()):
            raise RuntimeError("nonfinite actor pullback")
        vectors[estimator] = flat
        pullbacks[estimator] = {
            "norm": float(flat.norm()),
            "norm_squared": float(flat.square().sum()),
            "sha256": tensor_digest(flat),
        }
        torch.save(vectors, directory / "actor_pullbacks.pt")
    if bool(vectors["score_loo"].any()):
        raise RuntimeError("zero score control actor pullback is nonzero")
    drift = (first_output - torch.stack(centers).to(device)).double().norm(dim=-1)
    torch.save(
        {
            "packed_history": packed,
            "valid": valid,
            "actor_mean": first_output,
            "stored_mean": torch.stack(centers),
            "parameter_names": [
                name for name, value in actor.named_parameters() if value.requires_grad
            ],
        },
        directory / "actor_boundary.pt",
    )
    write_json(
        directory / "summary.json",
        {
            "prefix_count": len(rows),
            "actor_pullbacks": pullbacks,
            "actor_cosines": {
                f"{a}__{b}": cosine(vectors[a], vectors[b])
                for i, a in enumerate(ESTIMATORS)
                for b in ESTIMATORS[i + 1 :]
            },
            "actor_forward_repeated_exactly": True,
            "prefix_weighting": "equal fixed-prefix weights, divide by37",
            "actor_mu_drift": {
                "per_prefix_norm": drift.cpu().tolist(),
                "max_norm": float(drift.max()),
                "mean_norm": float(drift.mean()),
            },
            "limits": [
                "Single saved noise bank; realized error norms, not MSE or variance estimates.",
                "No learning outcome, unbiasedness claim or estimator winner.",
                "IEEE actor-center drift cannot change the structurally exact zero-return truth.",
                "Historical replay endpoint reported unchanged; it is not acceptance for this fresh zero-gradient estimand.",
            ],
        },
    )
    after = {
        name: state_digest(module)
        for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))
    }
    if before != after or any(
        value.grad is not None
        for module in (actor, critic, decoder)
        for value in module.parameters()
    ):
        raise RuntimeError("frozen model values/grad buffers changed")
    budget()
    write_json(
        directory / "compiled_sources.json",
        copy_compiled_sources(directory, cache_root),
    )
    artifacts = {
        str(path.relative_to(directory)): sha256_file(path)
        for path in directory.rglob("*")
        if path.is_file()
    }
    write_json(
        directory / "completion.json",
        {
            "status": "complete",
            "optimizer_updates": 0,
            "prefix_count": len(rows),
            "model_before": before,
            "model_after": after,
            "artifacts": artifacts,
            "elapsed_seconds": time.monotonic() - started,
        },
    )


if __name__ == "__main__":
    main()
