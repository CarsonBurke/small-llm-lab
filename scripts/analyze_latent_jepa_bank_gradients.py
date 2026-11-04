#!/usr/bin/env python3
"""Describe fixed-bank gradient errors and actor pullbacks; no model execution.

There are no variance-of-the-mean, MCSE, bootstrap, estimator-winner, gate-pass,
or learning claims. Coupled LOO observations are not independent replications.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postraining.latent_jepa.frozen_paths import recorded_path


ESTIMATORS = ("score_loo", "pathwise", "hybrid_loo")
COHORTS = ("all", "structurally_irrecoverable", "independent_unreached_recoverable")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode() + value.numpy().tobytes()).hexdigest()


def describe(values):
    values = [float(value) for value in values if value is not None]
    require(all(math.isfinite(value) for value in values), "nonfinite descriptive value")
    if not values:
        return {"n": 0}
    data = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "mean": float(data.mean()), "median": float(data.quantile(0.5)),
            "min": float(data.min()), "max": float(data.max())}


def cosine(left, right):
    denominator = float(left.norm() * right.norm())
    return float(left @ right) / denominator if denominator > 0 else None


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def audit(run):
    run = Path(run)
    require((run / "completion.json").is_file(), "incomplete saved-bank evaluation")
    completion = json.loads((run / "completion.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    require(protocol["schema"] == manifest["schema"] == "latent_jepa_bank_gradients/v1", "wrong schema")
    require(completion["status"] == "complete" and completion["optimizer_updates"] == 0, "evaluation incomplete or admits training")
    require(completion["model_before"] == completion["model_after"], "frozen model states changed")
    require(set(completion["model_before"]) == {"actor", "critic", "decoder"}, "missing model immutability checks")
    require(manifest["protocol"] == protocol and manifest["protocol_sha256"] == sha256_file(run / "protocol.json"),
            "protocol provenance mismatch")
    require(protocol["training"] == {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
                                    "training_data_passes": 0, "learned_v": False, "optimizer": None}, "training is forbidden")
    require(protocol["input_qualification"]["preregistered_audit_passed"] is False, "original input qualification lost")
    require(tuple(protocol["estimators"]) == ESTIMATORS and tuple(protocol["cohorts"]) == COHORTS, "predeclared methods/cohorts changed")
    require(protocol["analysis"]["coefficient"] == 1, "residual coefficient was tuned")
    for required in ("protocol.json", "manifest.json", "prefixes.jsonl", "summary.json", "action_estimators.pt", "actor_pullbacks.pt"):
        require(required in completion["artifacts"], f"unbound artifact: {required}")
    for name, digest in completion["artifacts"].items():
        path = (run / name).resolve()
        require(path.is_relative_to(run.resolve()) and path.is_file() and sha256_file(path) == digest,
                f"artifact identity changed: {name}")
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    require(sha256_file(snapshot / "snapshot.json") == protocol["source_snapshot"]["manifest_sha256"], "source snapshot manifest changed")
    snapshot_files = json.loads((snapshot / "snapshot.json").read_text())["sha256"]
    for relative, digest in snapshot_files.items():
        require(sha256_file(snapshot / relative) == digest, f"source snapshot changed: {relative}")
    runner = "run_latent_jepa_bank_gradients.py"
    require(sha256_file(run / "source" / runner) == manifest["script_sha256"] == sha256_file(snapshot / "scripts" / runner),
            "runner source mismatch")
    for name, digest in manifest["sources"].items():
        require(sha256_file(snapshot / "postraining" / "latent_jepa" / name) == digest, f"package source mismatch: {name}")
    require(manifest["parents"] == {"pretrain": protocol["pretrain_sha256"], "critic": protocol["critic_sha256"]}, "parent lineage mismatch")
    original_gate = Path(protocol["original_gate"]["path"])
    require(sha256_file(original_gate) == protocol["original_gate"]["sha256"]
            and json.loads(original_gate.read_text())["pass"] is False, "original failed gate changed")
    input_run = Path(protocol["input_run"])
    require(sha256_file(input_run / "completion.json") == protocol["input_completion_sha256"]
            == manifest["input_completion_sha256"], "input completion identity changed")
    input_completion = json.loads((input_run / "completion.json").read_text())
    require(input_completion["status"] == "complete" and input_completion["optimizer_updates"] == 0, "input bank invalid")
    for name, digest in input_completion["artifacts"].items():
        require(sha256_file(input_run / name) == digest, f"input artifact changed: {name}")
    input_prefixes = {row["prefix_id"]: row for row in jsonl(input_run / "prefixes.jsonl")}
    baselines = {row["prefix_id"]: row for row in jsonl(input_run / "records.jsonl")
                 if row["family"] == "mean" and row["direction"] == "baseline"}
    rows = jsonl(run / "prefixes.jsonl")
    require(len({row["prefix_id"] for row in rows}) == len(rows) == completion["prefix_count"] == len(input_prefixes),
            "duplicate or missing output prefixes")
    require({row["prefix_id"] for row in rows} == set(input_prefixes) == set(baselines), "input/output prefix cohorts differ")
    counts = {cohort: sum(bool(row["cohorts"][cohort]) for row in rows) for cohort in COHORTS}
    require(counts == protocol["expected_counts"] == summary["counts"], "cohort counts changed")
    require(summary["actor_forward_repeated_exactly"] is True, "actor arithmetic changed across VJPs")
    require(summary["maximum_critic_replay_logp_error"] <= protocol["baseline_logp_atol"], "critic baseline replay failed")
    require(len(summary["actor_mu_replay_drift"]["per_prefix_norms"]) == len(rows), "missing replay drift observations")
    return protocol, manifest, completion, summary, rows, input_prefixes, baselines


def analyze(run):
    run = Path(run)
    protocol, manifest, completion, summary, rows, inputs, baselines = audit(run)
    tensors = torch.load(run / "action_estimators.pt", map_location="cpu", weights_only=True)
    pullbacks = torch.load(run / "actor_pullbacks.pt", map_location="cpu", weights_only=True)
    require(set(tensors) == set(inputs), "missing action-estimator tensors")
    means = {}
    for row in rows:
        identity = row["prefix_id"]
        source, data = inputs[identity], tensors[identity]
        require(row["measurement_bank_sha256"] == source["measurement_bank_sha256"]
                and row["input_bank_sha256"] == source["bank_sha256"], "prefix noise identity changed")
        membership = {"all": True, "structurally_irrecoverable": not source["recoverable"],
                      "independent_unreached_recoverable": source["recoverable"] and not any(source["selection_mean_gold"])}
        require(row["cohorts"] == membership, "cohort selection changed")
        reward = data["reward"].double()
        require(torch.equal(reward, torch.tensor(baselines[identity]["outcomes_gold"], dtype=torch.float64)), "saved rewards changed")
        eps, q, dq = (data[name].double() for name in ("eps", "q", "dq"))
        count = protocol["measurement_continuations"]
        require(eps.shape == dq.shape == (count, 64) and reward.shape == q.shape == (count,), "estimator shape mismatch")
        require(all(bool(value.isfinite().all()) for value in (eps, q, dq)), "nonfinite estimator inputs")
        loo = lambda value: (value.sum() - value) / (len(value) - 1)
        residual = reward - q
        expected = {"score_loo": eps / protocol["scale"] * (reward - loo(reward))[:, None],
                    "pathwise": dq,
                    "hybrid_loo": dq + eps / protocol["scale"] * (residual - loo(residual))[:, None]}
        require(set(data["estimates"]) == set(ESTIMATORS), "unexpected action estimator")
        means[identity] = {}
        for name in ESTIMATORS:
            values = data["estimates"][name].double()
            torch.testing.assert_close(values, expected[name], atol=1e-9, rtol=1e-7)
            mean = values.mean(0)
            saved = row["estimators"][name]
            torch.testing.assert_close(mean, torch.tensor(saved["mean"], dtype=torch.float64), atol=1e-9, rtol=1e-7)
            require(math.isclose(float(mean.square().sum()), saved["mean_norm_squared"], rel_tol=1e-7, abs_tol=1e-30),
                    "per-prefix mean-vector norm disagrees with tensors")
            means[identity][name] = mean
        if membership["structurally_irrecoverable"]:
            require(not bool(reward.any()) and torch.equal(data["estimates"]["score_loo"], torch.zeros_like(data["estimates"]["score_loo"])),
                    "known-zero score estimator is not exactly zero")
    cohorts = {}
    for cohort in COHORTS:
        selected = [row for row in rows if row["cohorts"][cohort]]
        method = {}
        for name in ESTIMATORS:
            vectors = torch.stack([means[row["prefix_id"]][name] for row in selected])
            squared = vectors.square().sum(1)
            method[name] = {"per_prefix_sample_mean_squared_norm": describe(squared.tolist()),
                            "cohort_mean_vector_squared_norm": float(vectors.mean(0).square().sum()),
                            "per_prefix": {row["prefix_id"]: float(value) for row, value in zip(selected, squared)}}
        pairwise = {f"{left}__{right}": describe(cosine(means[row["prefix_id"]][left], means[row["prefix_id"]][right])
                                                for row in selected)
                    for index, left in enumerate(ESTIMATORS) for right in ESTIMATORS[index + 1:]}
        pw = method["pathwise"]["per_prefix_sample_mean_squared_norm"]
        hy = method["hybrid_loo"]["per_prefix_sample_mean_squared_norm"]
        ratios = [safe_ratio(method["hybrid_loo"]["per_prefix"][row["prefix_id"]],
                             method["pathwise"]["per_prefix"][row["prefix_id"]]) for row in selected]
        cohorts[cohort] = {"prefixes": len(selected), "methods": method, "per_prefix_pairwise_cosines": pairwise,
                           "hybrid_over_pathwise_ratio_of_mean_squared_norms": safe_ratio(hy["mean"], pw["mean"]),
                           "per_prefix_hybrid_over_pathwise_squared_norm_ratio": describe(ratios),
                           "true_gradient": "exactly zero" if cohort == "structurally_irrecoverable" else "unknown"}
    require(set(pullbacks) == set(COHORTS), "missing actor-pullback cohort")
    actor = {}
    for cohort in COHORTS:
        require(set(pullbacks[cohort]) == set(ESTIMATORS), "missing actor estimator")
        actor[cohort] = {"methods": {}, "pairwise_cosines": {}}
        for name in ESTIMATORS:
            vector = pullbacks[cohort][name].double()
            saved = summary["actor_pullbacks"][cohort][name]
            require(vector.ndim == 1 and bool(vector.isfinite().all()) and tensor_digest(vector) == saved["sha256"], "actor vector identity mismatch")
            require(math.isclose(float(vector.square().sum()), saved["norm_squared"], rel_tol=1e-7, abs_tol=1e-30)
                    and saved["prefixes"] == protocol["expected_counts"][cohort], "actor norm/count metadata mismatch")
            actor[cohort]["methods"][name] = {"norm_squared": saved["norm_squared"], "norm": saved["norm"]}
        for index, left in enumerate(ESTIMATORS):
            for right in ESTIMATORS[index + 1:]:
                value = cosine(pullbacks[cohort][left], pullbacks[cohort][right])
                saved = summary["actor_cosines"][cohort][f"{left}__{right}"]
                require(value == saved or value is not None and saved is not None and math.isclose(value, saved, abs_tol=1e-10), "actor cosine metadata mismatch")
                actor[cohort]["pairwise_cosines"][f"{left}__{right}"] = value
        actor[cohort]["hybrid_over_pathwise_squared_norm_ratio"] = safe_ratio(
            actor[cohort]["methods"]["hybrid_loo"]["norm_squared"], actor[cohort]["methods"]["pathwise"]["norm_squared"])
    require(not bool(pullbacks["structurally_irrecoverable"]["score_loo"].any()), "known-zero actor score pullback is not exactly zero")
    return {"schema": "latent_jepa_saved_bank_gradient_analysis/v1", "preregistered_input_audit_passed": False,
            "protocol_sha256": manifest["protocol_sha256"], "analyzer_sha256": sha256_file(Path(__file__)),
            "audits": {"frozen_states_unchanged": True, "optimizer_updates": 0, "counts": summary["counts"],
                       "source_and_artifact_hashes_verified": True, "known_zero_score_exact": True,
                       "actor_forward_repeated_exactly": True},
            "action_estimates": cohorts, "actor_pullbacks": actor,
            "actor_replay_drift": summary["actor_mu_replay_drift"],
            "critic_replay_max_logp_error": summary["maximum_critic_replay_logp_error"],
            "limits": ["One unchanged bank; no new actions, rewards, actor/critic/SFT updates or learned V.",
                       "Known-zero squared norms are realized conditional error/noise, not estimator sampling variance.",
                       "LOO samples are coupled. No per-action dispersion/C, MCSE, variance-of-mean, bootstrap or estimator winner is computed.",
                       "Outside the 37 structurally impossible events, true conditional gradients are unknown; score vectors are not ground truth.",
                       "Actor VJPs use one common IEEE FP32 graph and equal prefix weighting. Replay centers came from TF32; drift is reported.",
                       "The source diagnostic required a disclosed validator erratum; its original preregistered audit remains false.",
                       "The one-pass BF16 forward confound and untested identical-gradient-graph/optimizer-filter control remain unchanged.",
                       "No original gate decision, policy-learning claim or training authorization follows."]}


def render(result):
    def ratio_text(value):
        return f"{value:.6g}" if value is not None else "undefined (zero denominator)"

    lines = ["# Saved-bank critic gradient and actor-pullback analysis", "",
             "The input diagnostic's original preregistered audit remains false; its numerical validation erratum is preserved. This is descriptive analysis of one unchanged bank, with zero model updates.", "",
             "## Exact-zero fixed-past events", "",
             "For these 37 prefixes the true conditional gold gradient is exactly zero. The score estimator is exactly zero at finite C. The squared norm of each estimated mean vector measures this bank's realized error/noise; it is not a variance estimate or a fair global estimator contest.", "",
             "| Estimator | Mean squared norm | Median | Minimum | Maximum |",
             "| --- | ---: | ---: | ---: | ---: |"]
    known = result["action_estimates"]["structurally_irrecoverable"]
    for name in ESTIMATORS:
        value = known["methods"][name]["per_prefix_sample_mean_squared_norm"]
        lines.append(f"| {name} | {value['mean']:.8g} | {value['median']:.8g} | {value['min']:.8g} | {value['max']:.8g} |")
    lines += ["", f"The hybrid/pathwise ratio of cohort mean squared norms is {ratio_text(known['hybrid_over_pathwise_ratio_of_mean_squared_norms'])}. This single-bank descriptive ratio establishes neither variance reduction nor an estimator winner.", "",
              "## Actor pullbacks", "",
              "All methods use the same local IEEE FP32 actor graph and cohort normalization. Vectors are detached before the VJP. These are fixed-history tangent diagnostics, not learning outcomes.", "",
              "| Cohort | Score squared norm | Pathwise squared norm | Hybrid squared norm | Hybrid/pathwise |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for cohort, values in result["actor_pullbacks"].items():
        methods = values["methods"]
        ratio = values["hybrid_over_pathwise_squared_norm_ratio"]
        lines.append(f"| {cohort} | {methods['score_loo']['norm_squared']:.8g} | {methods['pathwise']['norm_squared']:.8g} | {methods['hybrid_loo']['norm_squared']:.8g} | {ratio_text(ratio)} |")
    drift = result["actor_replay_drift"]
    lines += ["", f"Actor replay center drift: mean norm {drift['mean_norm']:.6g}, maximum {drift['max_norm']:.6g}. Critic log-probability replay maximum error: {result['critic_replay_max_logp_error']:.6g}.", "",
              "The JSON includes all predeclared cohort norms, per-prefix realized squared norms, pairwise cosine summaries and actor-vector comparisons. The 207/all and 103/unreached cohorts have unknown true gradients; their score estimates are noisy comparators.", "", "## Limits", ""]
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
