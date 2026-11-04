#!/usr/bin/env python3
"""Audit and describe one fixed-bank exact-zero control; CPU tensor math only.

Per-state realized vector errors and pooled predictor pullbacks are distinct.
No variance, population MSE, confidence interval, estimator winner or gate pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postraining.latent_jepa.frozen_paths import recorded_path

ESTIMATORS = ("score_loo", "pathwise", "hybrid_loo")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode() + value.numpy().tobytes()).hexdigest()


def describe(values):
    values = [float(value) for value in values]
    require(values and all(math.isfinite(value) for value in values), "missing or nonfinite values")
    data = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "mean": float(data.mean()), "median": float(data.quantile(.5)),
            "min": float(data.min()), "max": float(data.max()), "zero_count": sum(value == 0 for value in values)}


def cosine(left, right):
    left, right = left.double().flatten(), right.double().flatten()
    denominator = float(left.norm() * right.norm())
    return float(left @ right) / denominator if denominator else None


def close_scalar(left, right, message):
    require(left == right or left is not None and right is not None and math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-30), message)


def verify_artifacts(root, artifacts):
    root = Path(root).resolve()
    for relative, digest in artifacts.items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and path.is_file() and sha256_file(path) == digest,
                f"artifact identity changed: {relative}")


def audit(run):
    run = Path(run)
    require((run / "completion.json").is_file(), "incomplete zero-support projection evaluation")
    completion, protocol, manifest = (read_json(run / name) for name in ("completion.json", "protocol.json", "manifest.json"))
    require(completion["status"] == "complete" and completion["optimizer_updates"] == 0, "incomplete run or optimizer updates")
    require(completion["model_before"] == completion["model_after"] and set(completion["model_before"]) == {"actor", "critic", "decoder"}, "model states changed or missing")
    require(protocol["schema"] == "latent_jepa_zero_support_projection/v1", "wrong schema")
    require(manifest["protocol"] == protocol and manifest["protocol_sha256"] == sha256_file(run / "protocol.json"), "protocol identity mismatch")
    require(protocol["training"] == {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0, "training_data_passes": 0, "learned_v": False, "optimizer": None}, "training forbidden")
    require(protocol["input_qualification"]["preregistered_audit_passed"] is False, "input audit qualification changed")
    require(tuple(protocol["estimators"]) == ESTIMATORS and protocol["analysis"]["coefficient"] == 1, "estimators changed")
    require(protocol["expected_prefix_count"] == 37 and protocol["continuations"] == 64 and protocol["scale"] == .05 and protocol["max_batch_rows"] == 1024, "population or sample budget changed")
    require(protocol["historical_logp_atol"] == protocol["repeat_logp_atol"] == 1e-5 and protocol["repeat_gradient_rtol"] == .02 and protocol["repeat_gradient_cosine_min"] == .99 and protocol["repeat_gradient_tiny"] == 1e-10, "numerical endpoints changed")
    required = {"protocol.json", "manifest.json", "prefixes.jsonl", "summary.json", "actor_pullbacks.pt", "actor_boundary.pt", "cached_full_parity.json", "compiled_sources.json", "vocabulary.json"} | {f"actor_forward_{name}.pt" for name in ESTIMATORS}
    require(required <= set(completion["artifacts"]), "required artifact unbound")
    verify_artifacts(run, completion["artifacts"])
    compiled = read_json(run / "compiled_sources.json")
    verify_artifacts(run, compiled)
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    snapshot_manifest = snapshot / "snapshot.json" if snapshot.is_dir() else snapshot
    require(sha256_file(snapshot_manifest) == protocol["source_snapshot"]["manifest_sha256"], "source manifest changed")
    verify_artifacts(snapshot_manifest.parent, read_json(snapshot_manifest)["sha256"])
    require(sha256_file(__file__) == sha256_file(snapshot_manifest.parent / "scripts" / Path(__file__).name), "analyzer differs from frozen snapshot")
    runner = "run_latent_jepa_zero_support_projection.py"
    require(sha256_file(run / runner) == manifest["script_sha256"] == sha256_file(snapshot_manifest.parent / "scripts" / runner), "runner identity changed")
    for name, digest in manifest["sources"].items():
        require(sha256_file(snapshot_manifest.parent / "postraining" / "latent_jepa" / name) == digest, f"package source changed: {name}")
    require(manifest["parents"] == {"pretrain": protocol["pretrain_sha256"], "critic": protocol["critic_sha256"]}, "parent lineage changed")
    gate = protocol["original_gate"]
    require(sha256_file(gate["path"]) == gate["sha256"] and read_json(gate["path"])["pass"] is False and gate["pass"] is False, "original failed gate changed")
    root = Path(protocol["input_run"])
    require(sha256_file(root / "completion.json") == protocol["input_completion_sha256"], "input bank identity changed")
    source_completion = read_json(root / "completion.json")
    require(source_completion["status"] == "complete" and source_completion["model_before"] == completion["model_before"], "input model state mismatch")
    verify_artifacts(root, source_completion["artifacts"])
    inputs = {row["prefix_id"]: row for row in jsonl(root / "prefixes.jsonl")}
    selected = [row["prefix_id"] for row in inputs.values() if not row["recoverable"]]
    rows = jsonl(run / "prefixes.jsonl")
    require(selected == protocol["prefix_ids"] == [row["prefix_id"] for row in rows] and len(set(selected)) == len(rows) == completion["prefix_count"] == 37, "incomplete, duplicate or altered population")
    baselines = {row["prefix_id"]: row for row in jsonl(root / "records.jsonl") if row["family"] == "mean" and row["direction"] == "baseline"}
    summary = read_json(run / "summary.json")
    require(summary["prefix_count"] == 37 and summary["actor_forward_repeated_exactly"] is True and summary["prefix_weighting"] == "equal fixed-prefix weights, divide by37", "predictor projection normalization changed")
    parity = read_json(run / "cached_full_parity.json")
    require(len(parity["gradient_goals"]) == 2, "missing cache parity goals")
    for goal in parity["gradient_goals"]:
        require(all(math.isfinite(goal[k]) for k in ("cached_norm", "full_norm")), "nonfinite parity")
        if goal["full_norm"] > 1e-10:
            require(goal["relative_error"] <= .02 and goal["cosine"] >= .99, "cached/full gradient parity failed")
    return protocol, manifest, completion, summary, rows, inputs, baselines, root


def repeat_metrics(first, second, protocol):
    first, second = first.double(), second.double()
    n1, n2 = float(first.norm()), float(second.norm())
    error = float((first - second).norm())
    agreement = cosine(first, second)
    relative = error / n1 if n1 else None
    mismatch = (n1 == 0) != (n2 == 0)
    tiny = max(n1, n2) <= protocol["repeat_gradient_tiny"]
    passed = not mismatch and (tiny or relative is not None and relative <= protocol["repeat_gradient_rtol"] and agreement is not None and agreement >= protocol["repeat_gradient_cosine_min"])
    return {"first_norm": n1, "second_norm": n2, "absolute_error": error, "relative_error": relative,
            "cosine": agreement, "both_tiny": tiny, "exact_zero_mismatch": mismatch, "pass": passed}


def analyze(run):
    run = Path(run)
    protocol, manifest, completion, summary, rows, inputs, baselines, root = audit(run)
    per_prefix, squared = [], {name: [] for name in ESTIMATORS}
    reasons = Counter()
    vocabulary = read_json(run / "vocabulary.json")
    require(len(vocabulary["text_piece_hex"]) == vocabulary["text_ids"] and vocabulary["end_answer"] >= vocabulary["text_ids"], "invalid loaded vocabulary descriptor")
    pieces = [bytes.fromhex(piece) for piece in vocabulary["text_piece_hex"]]
    for row in rows:
        identity = row["prefix_id"]
        source, baseline = inputs[identity], baselines[identity]
        require(row["role"] == source["role"] == "later" and row["t"] == source["t"] and row["prompt"] == source["prompt"], "prefix identity changed")
        require(row["input_bank_sha256"] == source["bank_sha256"] and row["measurement_bank_sha256"] == source["measurement_bank_sha256"], "saved noise identity changed")
        require(row["boundary_path"] in completion["artifacts"] and row["tensor_path"] in completion["artifacts"], "unbound prefix tensors")
        bank, boundary, data = load(root / source["bank_path"]), load(run / row["boundary_path"]), load(run / row["tensor_path"])
        proof = row["proof"]
        require(proof["reason"] == source["gold_support_reason"] and proof["past_tokens"] == bank["past_tokens"] and proof["end_answer_in_past"] is False and proof["true_conditional_gradient"] == "exact_zero_any_future", "zero-support proof mismatch")
        require(proof["fixed_prefix_bytes_hex"] == source["fixed_prefix_bytes_hex"], "fixed prefix bytes changed")
        if proof["reason"] == "incompatible_answer_prefix":
            require(proof["fixed_prefix_bytes_hex"] is not None and not source["gold"].encode("utf-8").startswith(bytes.fromhex(proof["fixed_prefix_bytes_hex"])), "fixed byte prefix does not exclude gold")
        else:
            require(proof["reason"] == "special_in_fixed_prefix" and proof["fixed_prefix_bytes_hex"] is None, "unsupported impossibility proof")
        past = proof["past_tokens"]
        require(vocabulary["end_answer"] not in past, "answer terminator already in fixed past")
        actual = b"".join(pieces[token] for token in past) if all(0 <= token < len(pieces) for token in past) else None
        require((actual.hex() if actual is not None else None) == proof["fixed_prefix_bytes_hex"], "loaded vocabulary does not reproduce fixed-prefix proof")
        require((actual is None) == (proof["reason"] == "special_in_fixed_prefix"), "parser-support proof category mismatch")
        reasons[proof["reason"]] += 1
        eps = bank["measurement"][:, source["t"]].float()
        require(torch.equal(boundary["history"], bank["history"]) and torch.equal(boundary["valid"], bank["history_valid"]) and torch.equal(boundary["mean"], bank["mean"]), "query history/center changed")
        require(torch.equal(boundary["eps"], eps) and torch.equal(data["eps"], eps), "query noise changed")
        expected_actions = bank["mean"].float() + protocol["scale"] * eps
        require(boundary["actions"].shape == (1024, 64) and torch.equal(boundary["actions"][:64], expected_actions) and torch.equal(boundary["actions"][64:128], expected_actions), "saved actions differ from prescribed center/noise")
        require(torch.equal(boundary["actions"][128:], expected_actions[:1].expand(896, -1)), "query padding changed")
        targets = [source["gold_codec_symbols"], source["wrong_codec_symbols"] if source["wrong"] is not None else source["gold_codec_symbols"]]
        require(torch.equal(boundary["targets"], torch.tensor(targets, dtype=boundary["targets"].dtype)), "codec target mismatch")
        for key, metadata in row["boundary_metadata"].items():
            value = boundary[key]
            require(list(value.shape) == metadata["shape"] and str(value.dtype) == metadata["dtype"] and list(value.stride()) == metadata["stride"] and value.storage_offset() == metadata["storage_offset"] and tensor_digest(value) == metadata["content_sha256"], f"boundary metadata changed: {key}")
        require(boundary["positions"].shape == (1024, 1) and bool((boundary["positions"] == int(boundary["valid"].sum())).all()), "query position mismatch")
        expected_mask = torch.cat([boundary["valid"], torch.ones((1, 1), dtype=torch.bool)], dim=1)[:, None, None, :].expand(1024, -1, -1, -1)
        require(torch.equal(boundary["mask"], expected_mask), "query valid mask mismatch")
        q, dq, reward = (data[name].double() for name in ("q", "dq", "R"))
        require(q.shape == reward.shape == (64,) and dq.shape == eps.shape == (64, 64) and data["logp"].shape == data["repeat_logp"].shape == (1024, 2), "query output shape mismatch")
        require(all(bool(value.isfinite().all()) for value in (q, dq, data["logp"], data["repeat_logp"], data["repeat_dq"])), "nonfinite critic outputs")
        require(bool(((q >= 0) & (q <= 1)).all()) and not bool(reward.any()) and baseline["outcomes_gold"] == [0] * 64, "known-zero return changed")
        torch.testing.assert_close(q, data["logp"][:64, 0].double().exp(), rtol=1e-6, atol=1e-15)
        torch.testing.assert_close(data["repeat_q"].double(), data["repeat_logp"][:64, 0].double().exp(), rtol=1e-6, atol=1e-15)
        repeat_error = float((data["logp"] - data["repeat_logp"]).abs().max())
        close_scalar(repeat_error, row["repeat_logp_max_error"], "repeat value metadata changed")
        require(repeat_error <= protocol["repeat_logp_atol"], "fresh repeat value endpoint failed")
        metrics = repeat_metrics(data["dq"], data["repeat_dq"], protocol)
        for key, value in metrics.items():
            if isinstance(value, bool) or value is None:
                require(row["gradient_repeat"][key] == value, f"repeat gradient metadata changed: {key}")
            else:
                close_scalar(value, row["gradient_repeat"][key], f"repeat gradient metadata changed: {key}")
        require(metrics["pass"], "fresh repeat gradient endpoint failed")
        historical = float((data["logp"][:64, 0].double() - torch.tensor(baseline["logp_gold"], dtype=torch.float64)).abs().max())
        close_scalar(historical, row["historical_max_logp_error"], "historical discrepancy metadata changed")
        require(row["historical_replay_pass"] == (historical <= protocol["historical_logp_atol"]), "historical endpoint flag changed")
        residual = reward - q
        loo = lambda value: (value.sum() - value) / 63
        expected = {"score_loo": eps.double() / protocol["scale"] * (reward - loo(reward))[:, None], "pathwise": dq,
                    "hybrid_loo": dq + eps.double() / protocol["scale"] * (residual - loo(residual))[:, None]}
        methods = {}
        require(set(data["estimates"]) == set(ESTIMATORS), "missing estimator")
        for name in ESTIMATORS:
            values = data["estimates"][name].double()
            torch.testing.assert_close(values, expected[name], rtol=1e-10, atol=1e-15)
            vector = values.mean(0)
            norm_squared = float(vector.square().sum())
            torch.testing.assert_close(vector, torch.tensor(row["estimators"][name]["mean"], dtype=torch.float64), rtol=1e-10, atol=1e-15)
            close_scalar(norm_squared, row["estimators"][name]["mean_norm_squared"], "mean-vector norm metadata changed")
            require(row["estimators"][name]["actions"] == 64, "sample count changed")
            methods[name] = {"sample_mean_vector": vector.tolist(), "squared_norm": norm_squared}
            squared[name].append(norm_squared)
        require(not bool(data["estimates"]["score_loo"].any()), "score constant-return control is nonzero")
        denominator = methods["pathwise"]["squared_norm"]
        per_prefix.append({"prefix_id": identity, "proof": proof, "methods": methods,
                           "hybrid_over_pathwise_squared_norm_ratio": methods["hybrid_loo"]["squared_norm"] / denominator if denominator else None,
                           "historical_max_logp_error": historical, "historical_replay_pass": row["historical_replay_pass"],
                           "fresh_repeat_logp_error": repeat_error, "fresh_gradient_repeat": metrics})
    require(dict(reasons) == protocol["population"]["support_reasons"], "proof cohort counts changed")
    pullbacks = load(run / "actor_pullbacks.pt")
    require(set(pullbacks) == set(ESTIMATORS), "missing pooled pullback")
    pooled = {"methods": {}, "pairwise_cosines": {}}
    lengths = set()
    for name in ESTIMATORS:
        vector = pullbacks[name]
        require(vector.ndim == 1 and bool(vector.isfinite().all()), "invalid pooled vector")
        lengths.add(len(vector))
        saved = summary["actor_pullbacks"][name]
        require(tensor_digest(vector) == saved["sha256"], "pooled vector identity mismatch")
        norm_squared = float(vector.double().square().sum())
        close_scalar(norm_squared, saved["norm_squared"], "pooled norm metadata mismatch")
        close_scalar(float(vector.double().norm()), saved["norm"], "pooled norm metadata mismatch")
        pooled["methods"][name] = {"norm_squared": norm_squared, "norm": saved["norm"]}
    require(len(lengths) == 1 and not bool(pullbacks["score_loo"].any()), "pooled shape or exact-zero score failure")
    for i, left in enumerate(ESTIMATORS):
        for right in ESTIMATORS[i + 1:]:
            key = f"{left}__{right}"
            value = cosine(pullbacks[left], pullbacks[right])
            close_scalar(value, summary["actor_cosines"][key], "pooled cosine metadata mismatch")
            pooled["pairwise_cosines"][key] = value
    actor = load(run / "actor_boundary.pt")
    require(actor["actor_mean"].shape == actor["stored_mean"].shape == (37, 64), "actor center shape mismatch")
    require(torch.equal(actor["stored_mean"], torch.stack([load(root / inputs[row["prefix_id"]]["bank_path"])["mean"] for row in rows])), "stored actor centers changed")
    for name in ESTIMATORS:
        require(torch.equal(load(run / f"actor_forward_{name}.pt"), actor["actor_mean"]), "predictor forwards differ between estimators")
    require(actor["parameter_names"] and len(set(actor["parameter_names"])) == len(actor["parameter_names"]) and all(name.startswith(("predictor_in.", "predictor.", "mu_proj.")) for name in actor["parameter_names"]), "unexpected predictor parameter set")
    for index, row in enumerate(rows):
        bank = load(root / inputs[row["prefix_id"]]["bank_path"])
        expected_history = bank["history"][0, bank["history_valid"][0]]
        require(torch.equal(actor["packed_history"][index, actor["valid"][index]], expected_history), "packed actor history mismatch")
    drift = (actor["actor_mean"] - actor["stored_mean"]).double().norm(dim=-1)
    torch.testing.assert_close(drift, torch.tensor(summary["actor_mu_drift"]["per_prefix_norm"], dtype=torch.float64), rtol=1e-7, atol=1e-15)
    ratios = [row["hybrid_over_pathwise_squared_norm_ratio"] for row in per_prefix]
    positive_ratios = [ratio for ratio in ratios if ratio is not None]
    pw_sum, hy_sum = sum(squared["pathwise"]), sum(squared["hybrid_loo"])
    return {"schema": "latent_jepa_zero_support_projection_analysis/v1", "protocol_sha256": manifest["protocol_sha256"],
            "analyzer_sha256": sha256_file(__file__), "input_preregistered_audit_passed": False, "original_gate_pass": False, "prior_15091_status": "failed",
            "audits": {"prefix_count": 37, "support_reasons": dict(reasons), "source_and_artifact_hashes_verified": True,
                       "frozen_states_unchanged": True, "optimizer_updates": 0, "fresh_query_repeat_passed": True, "exact_zero_score_verified": True},
            "per_state_squared_norms": {name: describe(values) for name, values in squared.items()}, "per_prefix": per_prefix,
            "hybrid_over_pathwise": {"ratio_of_summed_squared_norms": hy_sum / pw_sum if pw_sum else None,
                                       "per_state_ratio_summary": describe(positive_ratios) if positive_ratios else {"n": 0},
                                       "zero_denominator_count": ratios.count(None)},
            "pooled_predictor_pullbacks": pooled, "actor_center_drift": describe(drift.tolist()),
            "historical_replay": {"absolute_tolerance": 1e-5, "passed_prefixes": sum(row["historical_replay_pass"] for row in per_prefix), "prefixes": 37,
                                   "maximum_logp_error": max(row["historical_max_logp_error"] for row in per_prefix), "acceptance_endpoint_for_new_estimand": False},
            "limits": ["One existing finite noise bank: these are realized exact-zero-control errors, not variance or population MSE estimates.",
                       "LOO samples are coupled. No confidence interval, MCSE, unbiasedness proof, estimator winner or learning claim is computed.",
                       "Pooled predictor pullbacks can cancel across states; read every per-state vector/error alongside pooled norms.",
                       "Fixed-history predictor-only IEEE Jacobian at stored TF32 action centers; not an exact current-policy gradient.",
                       "Historical replay failures remain failures; old q is outside this fresh zero-truth estimand. MLQ15091 remains failed.",
                       "Original input preregistered audit remains false, original critic gate remains failed, and one-pass BF16 forward confound remains unresolved.",
                       "Saved Python compiler sources are not a complete portable kernel snapshot. No actor/SFT/critic training or new data passes occurred."]}


def render(result):
    lines = ["# Exact-zero support projection diagnostic", "", "One existing bank, 37 structurally impossible gold events, zero model updates. The original input audit remains false and original gate remains failed.", "",
             "| Estimator | Mean per-state squared norm | Median | Minimum | Maximum | Exact zeros |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in ESTIMATORS:
        row = result["per_state_squared_norms"][name]
        lines.append(f"| {name} | {row['mean']:.9g} | {row['median']:.9g} | {row['min']:.9g} | {row['max']:.9g} | {row['zero_count']} |")
    lines += ["", "These are realized errors against an exactly zero reference. Constant-reward score+LOO is exactly zero at finite C; this does not establish general superiority.", "",
              "Hybrid/pathwise descriptive ratios: " + json.dumps(result["hybrid_over_pathwise"], sort_keys=True), "",
              "| Pooled predictor pullback | Squared norm |", "| --- | ---: |"]
    for name in ESTIMATORS:
        lines.append(f"| {name} | {result['pooled_predictor_pullbacks']['methods'][name]['norm_squared']:.9g} |")
    lines += ["", "Pooled pairwise cosines: " + json.dumps(result["pooled_predictor_pullbacks"]["pairwise_cosines"], sort_keys=True), "",
              "Pooled cancellation is possible. Per-state estimates are retained below and in analysis.json.", "",
              "| Prefix | Proof | Score squared norm | Pathwise squared norm | Hybrid squared norm | Hybrid/pathwise | Historical 1e-5 pass |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for row in result["per_prefix"]:
        m = row["methods"]
        ratio = row["hybrid_over_pathwise_squared_norm_ratio"]
        lines.append(f"| {row['prefix_id']} | {row['proof']['reason']} | {m['score_loo']['squared_norm']:.9g} | {m['pathwise']['squared_norm']:.9g} | {m['hybrid_loo']['squared_norm']:.9g} | {ratio if ratio is not None else 'undefined'} | {row['historical_replay_pass']} |")
    lines += ["", "Historical replay: " + json.dumps(result["historical_replay"], sort_keys=True), "", "Actor-center drift: " + json.dumps(result["actor_center_drift"], sort_keys=True), ""]
    lines += ["- " + limit for limit in result["limits"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = analyze(args.run)
    output = args.output or args.run / "analysis"
    require(not output.exists(), "refusing to overwrite prior analysis")
    output.mkdir(parents=True)
    (output / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (output / "report.md").write_text(render(result))
    print(json.dumps({"status": "complete", "output": str(output), "prefixes": 37}))


if __name__ == "__main__":
    main()
