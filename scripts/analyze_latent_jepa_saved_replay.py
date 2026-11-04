#!/usr/bin/env python3
"""Audit saved numerical replay factors without executing a neural model.

Historical replay and same-process repeatability are distinct endpoints. No
threshold is relaxed and no estimator or actor-learning conclusion is issued.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postraining.latent_jepa.frozen_paths import recorded_path


FACTORS = ("transfer", "layout", "outer_tf32", "mode", "repeat")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode() + value.numpy().tobytes()).hexdigest()


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def maximum_difference(left, right):
    require(left.shape == right.shape and bool(left.isfinite().all()) and bool(right.isfinite().all()),
            "nonfinite or incompatible comparison tensors")
    return float((left.double() - right.double()).abs().max())


def cosine(left, right):
    left, right = left.flatten().double(), right.flatten().double()
    denominator = float(left.norm() * right.norm())
    return float(left @ right) / denominator if denominator > 0 else None


def gradient_comparison(left, right):
    if left is None or right is None:
        return None
    require(left.shape == right.shape and bool(left.isfinite().all()) and bool(right.isfinite().all()), "invalid gradients")
    left, right = left.double(), right.double()
    norm = float(left.norm())
    first, second = left.mean(0), right.mean(0)
    mean_norm = float(first.norm())
    return {"max_absolute_error": float((left - right).abs().max()),
            "left_raw_norm": norm, "right_raw_norm": float(right.norm()),
            "raw_cosine": cosine(left, right),
            "relative_vector_error": float((left - right).norm()) / norm if norm > 0 else None,
            "left_mean_gradient": first.tolist(), "right_mean_gradient": second.tolist(),
            "left_mean_norm": mean_norm, "right_mean_norm": float(second.norm()),
            "mean_gradient_cosine": cosine(first, second),
            "mean_relative_vector_error": float((first - second).norm()) / mean_norm if mean_norm > 0 else None}


def metadata_identity(value, metadata):
    require(list(value.shape) == metadata["shape"] and list(value.stride()) == metadata["stride"]
            and str(value.dtype) == metadata["dtype"] and value.storage_offset() == metadata["storage_offset"]
            and tensor_digest(value) == metadata["content_sha256"], "saved tensor metadata differs from actual tensor")


def audit(run):
    run = Path(run)
    require((run / "completion.json").exists(), "incomplete numerical replay characterization")
    completion = json.loads((run / "completion.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    require(completion["status"] == "characterization_complete" and completion["optimizer_updates"] == 0,
            "invalid completion status or optimizer updates")
    require(completion["model_before"] == completion["model_after"] and
            set(completion["model_before"]) == {"actor", "critic", "decoder"}, "frozen model states changed")
    require(protocol["schema"] == "latent_jepa_saved_replay/v1" and protocol["logp_atol"] == 1e-5,
            "unexpected schema or changed historical endpoint")
    require(protocol["repeats"] == 2 and protocol["continuations"] == 64, "predeclared repetition/count changed")
    require(manifest["protocol"] == protocol and manifest["protocol_sha256"] == sha256_file(run / "protocol.json"),
            "protocol identity changed")
    require(protocol["input_qualification"]["preregistered_audit_passed"] is False,
            "original diagnostic qualification was lost")
    require(protocol["prior_failure"]["job"] == 15091 and protocol["prior_failure"]["status_preserved"] == "failed",
            "prior failed endpoint disposition changed")
    require(protocol["training"] == {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
                                    "training_data_passes": 0, "learned_v": False, "optimizer": None}, "training is forbidden")
    require(tuple(protocol["transfer_modes"]) == ("full_then_slice", "slice_then_transfer")
            and tuple(protocol["layouts"]) == ("mixed_v3", "duplicate_pad")
            and protocol["outer_tf32"] == [True, False]
            and tuple(protocol["modes"]) == ("forward", "gold_vjp"), "predeclared factor set changed")
    for required in ("protocol.json", "manifest.json", "records.jsonl", "compiled_sources.json"):
        require(required in completion["artifacts"], f"unbound artifact: {required}")
    for relative, digest in completion["artifacts"].items():
        path = (run / relative).resolve()
        require(path.is_relative_to(run.resolve()) and path.is_file() and sha256_file(path) == digest,
                f"artifact identity changed: {relative}")
    compiled_sources = json.loads((run / "compiled_sources.json").read_text())
    for relative, digest in compiled_sources.items():
        require(sha256_file(run / relative) == digest, f"generated compiler source changed: {relative}")
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    require(sha256_file(snapshot / "snapshot.json") == protocol["source_snapshot"]["manifest_sha256"], "source snapshot manifest changed")
    for relative, digest in json.loads((snapshot / "snapshot.json").read_text())["sha256"].items():
        require(sha256_file(snapshot / relative) == digest, f"frozen source changed: {relative}")
    runner = "diagnose_latent_jepa_saved_replay.py"
    require(sha256_file(run / runner) == manifest["script_sha256"] == sha256_file(snapshot / "scripts" / runner), "runner provenance mismatch")
    for name, digest in manifest["sources"].items():
        require(sha256_file(snapshot / "postraining" / "latent_jepa" / name) == digest, f"package source mismatch: {name}")
    require(manifest["parent_digests"] == {"pretrain": protocol["pretrain_sha256"], "critic": protocol["critic_sha256"]},
            "frozen checkpoint lineage differs")
    gate = Path(protocol["original_gate"]["path"])
    require(sha256_file(gate) == protocol["original_gate"]["sha256"] and json.loads(gate.read_text())["pass"] is False,
            "original failed gate changed")
    source = Path(protocol["input_run"])
    require(sha256_file(source / "completion.json") == protocol["input_completion_sha256"] == manifest["input_completion_sha256"],
            "source completion identity changed")
    old_completion = json.loads((source / "completion.json").read_text())
    require(old_completion["status"] == "complete" and old_completion["model_before"] == completion["model_before"],
            "source state identity changed")
    for relative, digest in old_completion["artifacts"].items():
        require(sha256_file(source / relative) == digest, f"source bank changed: {relative}")
    require(sha256_file(Path(protocol["static_audit"]["path"])) == protocol["static_audit"]["sha256"], "predeclared static audit changed")
    records = read_jsonl(run / "records.jsonl")
    keyed = {}
    for row in records:
        key = (row["prefix_id"], *(row[factor] for factor in FACTORS))
        require(key not in keyed, "duplicate numerical characterization cell")
        keyed[key] = row
        for name in ("input_path", "cache_path", "output_path"):
            require(row[name] in completion["artifacts"], f"unbound tensor artifact: {name}")
    expected = set(itertools.product(protocol["prefix_ids"], protocol["transfer_modes"], protocol["layouts"],
                                     protocol["outer_tf32"], protocol["modes"], range(protocol["repeats"])))
    require(set(keyed) == expected and len(records) == completion["records"] == 96,
            "missing or additional factor cells")
    return protocol, manifest, completion, source, keyed


def analyze(run):
    run = Path(run)
    protocol, manifest, completion, source, records = audit(run)
    count, tolerance = protocol["continuations"], protocol["logp_atol"]
    source_prefixes = {row["prefix_id"]: row for row in read_jsonl(source / "prefixes.jsonl")}
    baselines = {row["prefix_id"]: row for row in read_jsonl(source / "records.jsonl")
                 if row["family"] == "mean" and row["direction"] == "baseline"}
    inputs, outputs, exact_inputs, cells = {}, {}, {}, []
    for key, row in records.items():
        identity = row["prefix_id"]
        if row["input_path"] not in inputs:
            data = load_tensor(run / row["input_path"])
            cache = load_tensor(run / row["cache_path"])
            bank = load_tensor(source / source_prefixes[identity]["bank_path"])
            eps = bank["measurement"][:, source_prefixes[identity]["t"]]
            origin = bank["mean"][None] + protocol["scale"] * eps
            require(torch.equal(data["actions"][:count], data["origin"]) and torch.equal(data["origin"], origin)
                    and torch.equal(data["eps_view"], eps), "first 64 actions do not equal the saved-noise origins")
            require(torch.equal(cache["history"], bank["history"]) and torch.equal(cache["valid"], bank["history_valid"])
                    and torch.equal(cache["mean"], bank["mean"]), "history, validity or mean differs from source bank")
            expected_positions = torch.full_like(data["positions"], int(bank["history_valid"].sum()))
            expected_mask = torch.cat([bank["history_valid"], torch.ones(1, 1, dtype=torch.bool)], 1)
            expected_mask = expected_mask.expand(len(data["actions"]), -1)[:, None, None]
            require(torch.equal(data["positions"], expected_positions) and torch.equal(data["mask"], expected_mask),
                    "current action positions/mask differ from stored fixed history")
            require(torch.equal(data["targets"], cache["targets"]), "target event changed")
            expected_targets = torch.tensor([source_prefixes[identity]["gold_codec_symbols"],
                                            source_prefixes[identity]["wrong_codec_symbols"]
                                            if source_prefixes[identity]["wrong"] is not None else source_prefixes[identity]["gold_codec_symbols"]])
            require(torch.equal(data["targets"], expected_targets), "target codec differs from stored named events")
            for name in ("actions", "origin", "positions", "mask", "targets"):
                metadata_identity(data[name], row["input_metadata"][name])
            metadata_identity(data["eps_view"], row["input_metadata"]["eps"])
            for actual, described in zip(cache["cache"], row["input_metadata"]["raw_caches"]):
                require(set(actual) == set(described), "cache component set changed")
                for name, value in actual.items():
                    metadata_identity(value, described[name])
            fingerprint = {"origin": tensor_digest(data["origin"]), "positions": tensor_digest(data["positions"]),
                           "mask": tensor_digest(data["mask"]), "targets": tensor_digest(data["targets"]),
                           "cache_path": row["cache_path"]}
            if identity in exact_inputs:
                require(exact_inputs[identity] == fingerprint, "fixed first-64 input/cache contract varies across factors")
            else:
                exact_inputs[identity] = fingerprint
            inputs[row["input_path"]] = data
        output = load_tensor(run / row["output_path"])
        require(tensor_digest(output["logp"]) == row["logp_sha256"]
                and tensor_digest(output["probability"]) == row["probability_sha256"], "output tensor identity mismatch")
        require((output["gold_gradient"] is None) == (row["mode"] == "forward"), "forward/VJP mode contract changed")
        if output["gold_gradient"] is not None:
            require(output["gold_gradient"].shape == (count, 64) and bool(output["gold_gradient"].isfinite().all()), "invalid gold VJP")
        expected = torch.tensor(baselines[identity]["logp_gold"])
        historical_error = maximum_difference(output["logp"][:count, 0], expected)
        require(historical_error == row["historical_max_logp_error"]
                and row["historical_replay_pass"] == (historical_error <= tolerance), "historical endpoint flag changed")
        outputs[key] = output
        cells.append({factor: row[factor] for factor in ("prefix_id", *FACTORS)} |
                     {"historical_max_logp_error": historical_error, "historical_replay_pass": historical_error <= tolerance,
                      "gold_gradient": gradient_comparison(output["gold_gradient"], output["gold_gradient"])})
    comparisons = []
    factor_values = {"transfer": protocol["transfer_modes"], "layout": protocol["layouts"],
                     "outer_tf32": protocol["outer_tf32"], "mode": protocol["modes"], "repeat": [0, 1]}
    for factor_index, factor in enumerate(FACTORS, 1):
        for key, left in outputs.items():
            if key[factor_index] != factor_values[factor][0]:
                continue
            other = list(key)
            other[factor_index] = factor_values[factor][1]
            other = tuple(other)
            right = outputs[other]
            comparison = {"factor": factor, "left_cell": list(key), "right_cell": list(other),
                          "max_logp_first64_difference": maximum_difference(left["logp"][:count], right["logp"][:count]),
                          "max_probability_first64_difference": maximum_difference(left["probability"][:count], right["probability"][:count]),
                          "first64_logp_bit_identical": torch.equal(left["logp"][:count], right["logp"][:count]),
                          "gold_gradient": gradient_comparison(left["gold_gradient"], right["gold_gradient"])}
            if factor == "repeat":
                all_error = maximum_difference(left["logp"], right["logp"])
                comparison.update(same_process_max_logp_error_all_rows=all_error, same_process_repeat_pass=all_error <= tolerance)
                row = records[key]
                repeat_name = Path(row["output_path"]).stem.rsplit("_r", 1)[0] + "_repeat.json"
                repeat = json.loads((run / repeat_name).read_text())
                require(repeat["max_logp_error"] == all_error and repeat["repeat_pass"] == (all_error <= tolerance), "same-process flag mismatch")
            comparisons.append(comparison)
    anchors = {}
    for identity in protocol["prefix_ids"]:
        before = load_tensor(run / "tensors" / f"{identity}_anchor_before.pt")
        after = load_tensor(run / "tensors" / f"{identity}_anchor_after.pt")
        anchor = json.loads((run / f"{identity}_sequence_anchor.json").read_text())
        error = maximum_difference(before, after)
        expected = torch.tensor(baselines[identity]["logp_gold"])
        historical_before = maximum_difference(before[:count, 0], expected)
        historical_after = maximum_difference(after[:count, 0], expected)
        require(anchor["max_logp_error"] == error and anchor["repeat_pass"] == (error <= tolerance)
                and anchor["historical_max_logp_error_before"] == historical_before
                and anchor["historical_max_logp_error_after"] == historical_after, "sequence anchor metadata mismatch")
        origin_identity = json.loads((run / f"{identity}_origin_identity.json").read_text())
        require(origin_identity["origin_equal"] is True and origin_identity["eps_equal"] is True, "transfer origin identity failed")
        rng = json.loads((run / f"{identity}_rng_comparison.json").read_text())
        rng_before = load_tensor(run / "tensors" / f"{identity}_rng_before.pt")
        rng_after = load_tensor(run / "tensors" / f"{identity}_rng_after.pt")
        require(rng["cpu_equal"] == torch.equal(rng_before["cpu"], rng_after["cpu"])
                and rng["cuda_equal"] == [torch.equal(left, right) for left, right in
                                         zip(rng_before["cuda"], rng_after["cuda"])], "RNG identity metadata mismatch")
        anchors[identity] = {**anchor, "historical_before_pass": historical_before <= tolerance,
                             "historical_after_pass": historical_after <= tolerance,
                             "origin_identity": origin_identity, "rng_comparison": rng}
    factor_summaries = {}
    for factor in FACTORS:
        selected = [comparison for comparison in comparisons if comparison["factor"] == factor]
        factor_summaries[factor] = {"paired_comparisons": len(selected),
                                    "max_logp_first64_difference": max(x["max_logp_first64_difference"] for x in selected),
                                    "max_probability_first64_difference": max(x["max_probability_first64_difference"] for x in selected),
                                    "bit_identical_pairs": sum(x["first64_logp_bit_identical"] for x in selected)}
    return {"schema": "latent_jepa_saved_replay_analysis/v1", "protocol_sha256": manifest["protocol_sha256"],
            "analyzer_sha256": sha256_file(Path(__file__)), "input_preregistered_audit_passed": False,
            "original_gate_pass": False, "prior_15091_status": "failed",
            "audits": {"complete_factor_cells": len(cells), "frozen_states_unchanged": True,
                       "optimizer_updates": 0, "input_first64_identity_verified": True,
                       "source_and_artifact_hashes_verified": True},
            "historical_endpoint": {"absolute_tolerance": tolerance, "relative_tolerance": 0,
                                    "passed_cells": sum(cell["historical_replay_pass"] for cell in cells), "cells": len(cells)},
            "same_process_endpoint": {"absolute_tolerance": tolerance, "relative_tolerance": 0,
                                      "passed_repeat_pairs": sum(c["same_process_repeat_pass"] for c in comparisons if c["factor"] == "repeat"),
                                      "repeat_pairs": sum(c["factor"] == "repeat" for c in comparisons)},
            "factor_summaries": factor_summaries, "cells": cells, "factor_comparisons": comparisons,
            "canonical_sequence_anchors": anchors,
            "limits": ["Exact historical action/cache bytes and compiled artifacts were not stored. Reconstructed mathematical inputs do not establish original-process arithmetic identity.",
                       "Observed factor-associated differences characterize this process; they do not isolate an unobserved kernel, allocator or compiler-history cause.",
                       "Same-process repeatability and historical replay retain separate unchanged absolute 1e-5 endpoints.",
                       "This is numerical characterization only: no new rollout, data pass, optimizer, learned V, estimator winner or actor-learning result.",
                       "No automatic expansion to the 207-state estimator evaluation follows. MLQ15091 remains failed.",
                       "The original gate failure, source diagnostic audit erratum and one-pass BF16 compiled-forward confound remain preserved."]}


def render(result):
    lines = ["# Saved critic-query numerical replay characterization", "",
             "Historical replay and same-process repeatability are separate endpoints with unchanged absolute tolerance 1e-5. MLQ15091 remains failed. This characterization does not validate estimators, actor updates or the original gate.", "",
             f"All {result['audits']['complete_factor_cells']} predeclared cells passed input/provenance audits. First 64 actions, targets, masks, positions and fixed caches agree across the factor cells; frozen model states are unchanged.", "",
             f"Historical replay passed {result['historical_endpoint']['passed_cells']}/{result['historical_endpoint']['cells']} cells. Same-process repeated calls passed {result['same_process_endpoint']['passed_repeat_pairs']}/{result['same_process_endpoint']['repeat_pairs']} pairs. Neither endpoint substitutes for the other.", "",
             "| Changed factor | Paired comparisons | First64 logp maximum difference | First64 probability maximum difference | Bit-identical pairs |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, summary in result["factor_summaries"].items():
        lines.append(f"| {name} | {summary['paired_comparisons']} | {summary['max_logp_first64_difference']:.8g} | {summary['max_probability_first64_difference']:.8g} | {summary['bit_identical_pairs']} |")
    lines += ["", "## Canonical anchors across the full factor sequence", "",
              "| Prefix | Same-process max logp error | Same-process endpoint | Historical error before | Historical error after |",
              "| --- | ---: | --- | ---: | ---: |"]
    for identity, anchor in result["canonical_sequence_anchors"].items():
        lines.append(f"| {identity} | {anchor['max_logp_error']:.8g} | {'pass' if anchor['repeat_pass'] else 'failed'} | {anchor['historical_max_logp_error_before']:.8g} | {anchor['historical_max_logp_error_after']:.8g} |")
    lines += ["", "The JSON records every cell, paired value/probability comparisons, raw and mean gold-gradient norms, cosines and relative vector errors. Numerical differences associated with a factor are evidence about the replay contract, not proof of a particular hidden backend mechanism.", "", "## Limits", ""]
    lines += [f"- {value}" for value in result["limits"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.run_dir / "analysis"
    require(not output.exists(), "analysis output already exists")
    result = analyze(args.run_dir)
    output.mkdir(parents=True)
    (output / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (output / "report.md").write_text(render(result))
    print(output / "report.md")


if __name__ == "__main__":
    main()
