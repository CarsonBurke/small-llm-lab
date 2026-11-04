#!/usr/bin/env python3
"""Characterize saved critic-query replay on fixed, predeclared bank states.

No noise is regenerated, no rollout is executed and no parameter is updated.
Historical replay and within-process repeatability are separate endpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from postraining.latent_jepa.critic import CODECS, Critic
from postraining.latent_jepa.env import load_pretrained
from postraining.latent_jepa.frozen_diagnostic import (
    FrozenEngine, conditions, critic_precision, pad_rows, repeat_caches, state_digest, tensor_digest,
)
import postraining.latent_jepa.frozen_diagnostic as engine_source
from postraining.latent_jepa.gate import load_grader
from postraining.latent_jepa.model import padded_layout
from postraining.latent_jepa.runs import load_parent, main_checkout, sha256_file, source_hashes
from postraining.latent_jepa.frozen_paths import recorded_path


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")


def saved_units(prefix, family, device):
    units = {}
    for name, info in prefix["directions"][family].items():
        vector = torch.tensor(info["vector"], dtype=torch.float32, device=device)
        units[name] = vector if name == "random" else vector/info["norm"] if info["norm"] > 0 else torch.zeros_like(vector)
    return units


def reconstruct_origin(bank, prefix, scale, device, transfer):
    if transfer == "full_then_slice":
        measurement = bank["measurement"].to(device)
        eps = measurement[:, prefix["t"]]
    elif transfer == "slice_then_transfer":
        eps = bank["measurement"][:, prefix["t"]].to(device)
    else:
        raise ValueError("unknown noise-transfer factor")
    return bank["mean"].to(device)[None] + scale*eps, eps


def reconstruct_chunk(bank, prefix, source_protocol, device, transfer, family="mean", offset=0):
    c = source_protocol["measurement_continuations"]
    if family == "mean":
        origin, eps = reconstruct_origin(bank, prefix, source_protocol["scale"], device, transfer)
    else:
        origin = bank["z0"].to(device)[None].expand(c, -1)
        eps = bank["measurement"].to(device)[:, prefix["t"]]
    grid = conditions(source_protocol["radii"], prefix["wrong"] is not None)
    count = source_protocol["max_batch_rows"]//c-1
    selected = [grid[0], *grid[1:][offset:offset+count]]
    units = saved_units(prefix, family, device)
    actions = torch.cat([origin if item["direction"] == "baseline" else
                         origin+item["sign"]*item["radius"]*units[item["direction"]] for item in selected])
    return pad_rows(actions, source_protocol["max_batch_rows"]), origin, eps, selected


def tensor_metadata(value):
    return {"shape": list(value.shape), "stride": list(value.stride()), "dtype": str(value.dtype),
            "device": str(value.device), "storage_offset": value.storage_offset(),
            "storage_nbytes": value.untyped_storage().nbytes(), "content_sha256": tensor_digest(value)}


def compiler_config():
    return {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cuda_autocast": torch.is_autocast_enabled("cuda"),
            "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "dynamo_suppress_errors": torch._dynamo.config.suppress_errors,
            "compile": {"fullgraph": True, "dynamic": True, "backend": "inductor", "mode": "default"}}


def rng_snapshot():
    return {"cpu": torch.random.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def compiler_cache_root(directory):
    configured = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not configured:
        raise ValueError("an explicit external TORCHINDUCTOR_CACHE_DIR is required")
    root = Path(configured).resolve()
    if root == directory or root.is_relative_to(directory) or directory.is_relative_to(root):
        raise ValueError("compiler cache must be outside and disjoint from the fresh run directory")
    return root


def copy_compiled_sources(directory, cache_root):
    """Archive generated source, leaving mutable compiler binaries external."""
    copied = {}
    for source in sorted(cache_root.rglob("*.py")):
        if not source.is_file():
            continue
        destination = directory/"compiled_sources"/source.relative_to(cache_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied[str(destination.relative_to(directory))] = sha256_file(destination)
    return copied


def assert_origin_identity(bank, prefix, scale, device):
    full, full_eps = reconstruct_origin(bank, prefix, scale, device, "full_then_slice")
    packed, packed_eps = reconstruct_origin(bank, prefix, scale, device, "slice_then_transfer")
    result = {"origin_equal": torch.equal(full, packed), "eps_equal": torch.equal(full_eps, packed_eps),
              "full_origin": tensor_metadata(full), "packed_origin": tensor_metadata(packed),
              "full_eps": tensor_metadata(full_eps), "packed_eps": tensor_metadata(packed_eps)}
    if not result["origin_equal"] or not result["eps_equal"]:
        raise RuntimeError("noise transfer changes saved intervention values")
    return result


def query_inputs(state, actions, targets):
    rows = len(actions)
    positions = torch.full((rows, 1), state["prompt_length"]+state["t"], dtype=torch.long, device=actions.device)
    valid = torch.cat([state["valid"], torch.ones(1, 1, device=actions.device, dtype=torch.bool)], 1)
    return positions, valid.expand(rows, -1)[:, None, None], repeat_caches(state["critic_caches"], rows), targets


def query_boundary(engine, state, actions, targets, continuations, mode):
    """Use the original full query population; one optional gold-only VJP."""
    positions, mask, caches, targets = query_inputs(state, actions, targets)
    with critic_precision(), torch.enable_grad():
        live = actions.detach().requires_grad_(True)
        logp = engine.critic_query(live, caches, positions, mask, targets)
        probability = logp.exp()
        saved_logp, saved_probability = logp.detach().clone(), probability.detach().clone()
        gradient = None
        if mode == "gold_vjp":
            gradient = torch.autograd.grad(probability[:continuations, 0].sum(), live, retain_graph=False)[0][:continuations].detach()
        elif mode != "forward":
            raise ValueError("unknown query mode")
    return saved_logp, saved_probability, gradient


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args(argv)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol changed")
    protocol = json.loads(args.protocol.read_text())
    if protocol["schema"] != "latent_jepa_saved_replay/v1" or protocol["logp_atol"] != 1e-5 or protocol["repeats"] != 2:
        raise SystemExit("unrecognized replay protocol or numerical endpoints")
    if protocol["training"] != {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
                                "training_data_passes": 0, "learned_v": False, "optimizer": None}:
        raise SystemExit("training forbidden")
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    snapshot = snapshot/"snapshot.json" if snapshot.is_dir() else snapshot
    if sha256_file(snapshot) != protocol["source_snapshot"]["manifest_sha256"]:
        raise SystemExit("source snapshot changed")
    for relative, digest in json.loads(snapshot.read_text())["sha256"].items():
        if sha256_file(snapshot.parent/relative) != digest:
            raise SystemExit(f"source changed: {relative}")
    started = time.monotonic()
    def budget():
        if time.monotonic()-started > protocol["protocol_seconds"]:
            raise RuntimeError("bounded characterization time expired")
    root = Path(protocol["input_run"])
    if sha256_file(root/"completion.json") != protocol["input_completion_sha256"]:
        raise SystemExit("input completion changed")
    completion = json.loads((root/"completion.json").read_text())
    if completion["status"] != "complete" or completion["optimizer_updates"] != 0:
        raise SystemExit("input bank invalid")
    for relative, digest in completion["artifacts"].items():
        if sha256_file(root/relative) != digest:
            raise SystemExit(f"saved bank changed: {relative}")
    old_manifest = json.loads((root/"manifest.json").read_text())
    old_protocol = json.loads((root/"protocol.json").read_text())
    if (protocol["outer_tf32"] != [True, False] or
            protocol["transfer_modes"] != ["full_then_slice", "slice_then_transfer"] or
            protocol["layouts"] != ["mixed_v3", "duplicate_pad"] or
            protocol["modes"] != ["forward", "gold_vjp"]):
        raise SystemExit("unrecognized factor construction/order")
    for key, old_key in (("scale", "scale"), ("continuations", "measurement_continuations"),
                         ("max_batch_rows", "max_batch_rows"), ("radii", "radii")):
        if protocol[key] != old_protocol[old_key]:
            raise SystemExit(f"historical construction differs: {key}")
    if sha256_file(Path(engine_source.__file__)) != old_manifest["sources"]["frozen_diagnostic.py"]:
        raise SystemExit("original engine changed")
    prefixes = {p["prefix_id"]: p for p in jsonl(root/"prefixes.jsonl")}
    baselines = {row["prefix_id"]: row for row in jsonl(root/"records.jsonl")
                 if row["family"] == "mean" and row["direction"] == "baseline"}
    if any(identity not in prefixes for identity in protocol["prefix_ids"]):
        raise SystemExit("predeclared prefix absent")
    directory = Path(protocol["output_dir"]).resolve()
    cache_root = compiler_cache_root(directory)
    if cache_root != Path(protocol["compiler_cache_root"]).resolve():
        raise SystemExit("compiler cache environment differs from protocol")
    if directory.exists() or not directory.is_relative_to((main_checkout()/"postraining/runs").resolve()):
        raise SystemExit("output must be a fresh canonical directory")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA mandatory; no model CPU fallback")
    directory.mkdir()
    (directory/"tensors").mkdir()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.suppress_errors = False
    device = torch.device("cuda")
    pre = load_pretrained(Path(protocol["pretrain"]), device, arm="latent")
    saved, critic_sha = load_parent(Path(protocol["critic"]))
    if pre.digest != protocol["pretrain_sha256"] or critic_sha != protocol["critic_sha256"]:
        raise SystemExit("parent mismatch")
    actor, env = pre.model.eval().requires_grad_(False), pre.env
    decoder, _ = load_grader(None, actor, device)
    critic = Critic(actor.cfg, saved["hidden"], CODECS[saved["codec"]]).to(device)
    critic.load_state_dict(saved["critic"])
    critic.eval().requires_grad_(False)
    engine = FrozenEngine(actor, decoder, critic, env, old_protocol["scale"], old_protocol["max_batch_rows"])
    before = {name: state_digest(module) for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))}
    if before != completion["model_before"]:
        raise RuntimeError("loaded frozen models do not match original input states")
    shutil.copy2(args.protocol, directory/"protocol.json")
    shutil.copy2(__file__, directory/Path(__file__).name)
    with critic_precision():
        critic_config = compiler_config()
    write_json(directory/"manifest.json", {"protocol": protocol, "protocol_sha256": args.protocol_sha256,
               "sources": source_hashes(), "script_sha256": sha256_file(Path(__file__)), "torch": torch.__version__,
               "device": torch.cuda.get_device_name(), "input_completion_sha256": protocol["input_completion_sha256"],
               "compiler_config": compiler_config(),
               "critic_compiler_config": critic_config,
               "compiler_cache_root": str(cache_root),
               "parent_digests": {"pretrain": pre.digest, "critic": critic_sha}})
    rows, parity_roles = [], set()
    c = old_protocol["measurement_continuations"]
    with open(directory/"records.jsonl", "w") as stream:
        for identity in protocol["prefix_ids"]:
            budget()
            prefix = prefixes[identity]
            bank = torch.load(root/prefix["bank_path"], map_location="cpu", weights_only=False)
            write_json(directory/f"{identity}_origin_identity.json",
                       assert_origin_identity(bank, prefix, old_protocol["scale"], device))
            history, valid = bank["history"].to(device), bank["history_valid"].to(device)
            state = {"history": history, "valid": valid, "t": prefix["t"], "prompt_length": int(valid.sum())-prefix["t"]}
            positions, mask = padded_layout(valid, actor.cfg.max_len)
            caches = [{} for _ in critic.trunk.blocks]
            with critic_precision(), torch.enable_grad():
                features = engine.critic_step(history.detach().requires_grad_(True), caches, positions, mask)
            del features
            state["critic_caches"] = [{k: v.detach() for k, v in cache.items()} for cache in caches]
            targets = env.encode([prefix["gold"], prefix["wrong"] if prefix["wrong"] is not None else prefix["gold"]], device)
            expected_targets = torch.tensor([prefix["gold_codec_symbols"], prefix["wrong_codec_symbols"]
                                           if prefix["wrong"] is not None else prefix["gold_codec_symbols"]], device=device)
            if not torch.equal(targets, expected_targets):
                raise RuntimeError("saved target codec does not match original query")
            # Original critic-only call order, using saved inputs; no actor rollout.
            direction = bank["direction"].to(device)
            d = len(direction)
            gradient_actions = torch.cat([bank["z0"].to(device)[None].expand(d, -1),
                                         bank["mean"].to(device)[None]+old_protocol["scale"]*direction])
            engine.query(state, gradient_actions, targets, gradients=True)
            if prefix["role"] not in parity_roles:
                parity = engine.parity(state, gradient_actions[d:], targets)
                write_json(directory/f"{prefix['role']}_parity.json", parity)
                parity_roles.add(prefix["role"])
            active = conditions(old_protocol["radii"], prefix["wrong"] is not None)
            per_chunk = old_protocol["max_batch_rows"]//c-1
            for offset in range(0, len(active)-1, per_chunk):
                action_chunk, _, _, _ = reconstruct_chunk(bank, prefix, old_protocol, device, "full_then_slice", "action", offset)
                query_boundary(engine, state, action_chunk, targets, c, "forward")
            state_path = f"tensors/{identity}_cache.pt"
            # torch.save preserves shared CUDA-storage/view relationships in caches.
            torch.save({"history": history, "valid": valid, "cache": state["critic_caches"],
                        "targets": targets, "mean": bank["mean"]}, directory/state_path)
            rng_before = rng_snapshot()
            torch.save(rng_before, directory/f"tensors/{identity}_rng_before.pt")
            anchor_actions, _, _, _ = reconstruct_chunk(bank, prefix, old_protocol, device, "full_then_slice")
            torch.backends.cuda.matmul.allow_tf32 = True
            anchor_before, _, _ = query_boundary(engine, state, anchor_actions, targets, c, "forward")
            torch.save(anchor_before, directory/f"tensors/{identity}_anchor_before.pt")
            for outer_tf32 in protocol["outer_tf32"]:
                torch.backends.cuda.matmul.allow_tf32 = outer_tf32
                for transfer in protocol["transfer_modes"]:
                    mixed, origin, eps, descriptors = reconstruct_chunk(bank, prefix, old_protocol, device, transfer)
                    for layout in protocol["layouts"]:
                        actions = mixed if layout == "mixed_v3" else pad_rows(torch.cat([origin, origin]), engine.max_rows)
                        positions, mask, expanded_cache, _ = query_inputs(state, actions, targets)
                        label = f"{identity}_tf32{int(outer_tf32)}_{transfer}_{layout}"
                        input_path = f"tensors/{label}_inputs.pt"
                        torch.save({"actions": actions, "origin": origin, "eps_view": eps,
                                    "positions": positions, "mask": mask, "targets": targets,
                                    "descriptors": descriptors}, directory/input_path)
                        metadata = {"actions": tensor_metadata(actions), "origin": tensor_metadata(origin),
                                    "eps": tensor_metadata(eps), "positions": tensor_metadata(positions), "mask": tensor_metadata(mask),
                                    "targets": tensor_metadata(targets), "raw_caches": [{k: tensor_metadata(v) for k,v in cache.items()}
                                                                                         for cache in state["critic_caches"]],
                                    "expanded_caches": [{k: tensor_metadata(v) for k,v in cache.items()} for cache in expanded_cache]}
                        for mode in protocol["modes"]:
                            outputs = []
                            for repeat in range(protocol["repeats"]):
                                budget()
                                logp, probability, gradient = query_boundary(engine, state, actions, targets, c, mode)
                                output_path = f"tensors/{label}_{mode}_r{repeat}.pt"
                                torch.save({"logp": logp, "probability": probability, "gold_gradient": gradient}, directory/output_path)
                                expected = torch.tensor(baselines[identity]["logp_gold"], device=device)
                                historical_error = float((logp[:c, 0]-expected).abs().max())
                                row = {"prefix_id": identity, "transfer": transfer, "layout": layout, "mode": mode,
                                       "outer_tf32": outer_tf32, "repeat": repeat, "historical_max_logp_error": historical_error,
                                       "historical_replay_pass": historical_error <= protocol["logp_atol"],
                                       "input_path": input_path, "cache_path": state_path, "output_path": output_path,
                                       "input_metadata": metadata, "logp_sha256": tensor_digest(logp),
                                       "probability_sha256": tensor_digest(probability), "compiler_config": compiler_config()}
                                outputs.append(logp.cpu())
                                rows.append(row)
                                stream.write(json.dumps(row, allow_nan=False)+"\n")
                                stream.flush()
                            repeat_error = float((outputs[0]-outputs[1]).abs().max())
                            write_json(directory/f"{label}_{mode}_repeat.json",
                                       {"max_logp_error": repeat_error, "repeat_pass": repeat_error <= protocol["logp_atol"]})
                            print(f"{label}/{mode} history={rows[-1]['historical_max_logp_error']:.8g} repeat={repeat_error:.8g}", flush=True)
            torch.backends.cuda.matmul.allow_tf32 = True
            anchor_after, _, _ = query_boundary(engine, state, anchor_actions, targets, c, "forward")
            torch.save(anchor_after, directory/f"tensors/{identity}_anchor_after.pt")
            anchor_error = float((anchor_before-anchor_after).abs().max())
            write_json(directory/f"{identity}_sequence_anchor.json",
                       {"max_logp_error": anchor_error, "repeat_pass": anchor_error <= protocol["logp_atol"],
                        "historical_max_logp_error_before": float((anchor_before[:c,0]-torch.tensor(baselines[identity]["logp_gold"],device=device)).abs().max()),
                        "historical_max_logp_error_after": float((anchor_after[:c,0]-torch.tensor(baselines[identity]["logp_gold"],device=device)).abs().max()),
                        "input_sha256": tensor_digest(anchor_actions)})
            rng_after = rng_snapshot()
            torch.save(rng_after, directory/f"tensors/{identity}_rng_after.pt")
            write_json(directory/f"{identity}_rng_comparison.json",
                       {"cpu_equal": torch.equal(rng_before["cpu"],rng_after["cpu"]),
                        "cuda_equal": [torch.equal(a,b) for a,b in zip(rng_before["cuda"],rng_after["cuda"])]})
    after = {name: state_digest(module) for name, module in (("actor", actor), ("critic", critic), ("decoder", decoder))}
    if before != after:
        raise RuntimeError("frozen model changed")
    budget()
    compile_sources = copy_compiled_sources(directory, cache_root)
    write_json(directory/"compiled_sources.json", compile_sources)
    artifacts = {str(path.relative_to(directory)): sha256_file(path) for path in directory.rglob("*") if path.is_file()}
    write_json(directory/"completion.json", {"status": "characterization_complete", "optimizer_updates": 0,
               "model_before": before, "model_after": after, "records": len(rows), "artifacts": artifacts,
               "elapsed_seconds": time.monotonic()-started,
               "interpretation": "Historical/repeat endpoint failures remain failures; this completion does not validate estimators or actor updates."})


if __name__ == "__main__":
    main()
