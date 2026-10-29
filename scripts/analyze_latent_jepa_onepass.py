#!/usr/bin/env python3
"""Audit completed one-pass SFT records and compare fixed dev endpoints.

Reads metadata, saved outcomes and checkpoint bytes; never imports a model.
The production CLI requires all four registered 64k/1000-update runs complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import unicodedata

from analyze_latent_jepa_posttraining import jsonl, keyed, paired


RUN_NAMES = {f"{arm}_{interface}": f"ljepa_onepass_{arm}_{interface}_64k_v1_20261026"
             for arm in ("latent", "token") for interface in ("frozen", "unfrozen")}
EXPECTED_EXAMPLES = 64000
EXPECTED_UPDATES = 1000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def question_id(question):
    normalized = " ".join(unicodedata.normalize("NFC", question).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def digest_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-8)


def endpoint(path, step, metric, arm):
    rows = jsonl(path / f"outcomes_dev_{step:04d}.jsonl")
    outcomes = keyed(rows)
    ids = [r["id"] for r in rows]
    require(len(set(ids)) == len(ids), "duplicate normalized question IDs in dev outcomes")
    require(all(r["id"] == question_id(r["question"]) for r in rows), "dev ID/question mismatch")
    require(len(rows) == metric["prompts"], "dev outcome count differs from metrics")
    require(close(sum(r["reward"] for r in rows) / len(rows), metric["accuracy"]),
            "saved dev rewards disagree with accuracy")
    modules = {r["module"] for r in rows}
    for module in modules:
        group = [r for r in rows if r["module"] == module]
        require(close(sum(r["reward"] for r in group) / len(group), metric[f"module/{module}"]),
                "saved module rewards disagree with metrics")
    require(math.isfinite(metric["teacher_forced_answer_ce"]), "nonfinite heldout answer CE")
    require(metric["teacher_forced_eval_backward_passes"] == 0, "heldout CE received backward passes")
    require(metric["teacher_forced_eval_tokens"] > 0, "missing heldout CE target exposure")
    if arm == "latent":
        require(all(r["bottleneck_reward"] in (0, 1) for r in rows), "missing/bad bottleneck rewards")
        bottleneck = sum(r["bottleneck_reward"] for r in rows) / len(rows)
        require(close(bottleneck, metric["bottleneck_accuracy"]), "bottleneck outcomes/metric mismatch")
        require(close(bottleneck - metric["accuracy"], metric["bottleneck_gap"]), "bottleneck gap mismatch")
    return outcomes, ids


def audit_run(path, *, expected_examples=EXPECTED_EXAMPLES, expected_updates=EXPECTED_UPDATES):
    require((path / "final.pt").is_file() and (path / "exposure_audit.json").is_file(),
            f"{path}: incomplete; final checkpoint and exposure audit required")
    manifest = json.loads((path / "manifest.json").read_text())
    contract = manifest["contract"]
    require(contract["stage"] == "sft_onepass", "wrong experiment stage")
    sft, dataset = contract["sft"], contract["dataset"]
    require(sft["updates"] == sft["max_updates"] == expected_updates, "wrong optimizer update budget")
    require(sft["passes"] == 1 and sft["minibatch_replay"] == sft["optimizer_retries"] == 0,
            "contract permits replay, retries or extra passes")
    require(sft["sealed_evaluation"] is False, "sealed evaluation is outside this comparison")
    require(sft["selection"] == "fixed last update; no dev-based checkpoint selection", "checkpoint selection changed")
    require("ALL dev/sealed" in dataset["rule"] and "without replacement" in dataset["rule"],
            "missing full-heldout exclusion/no-replacement planner rule")
    require(not list(path.glob("*sealed*.jsonl")), "unexpected sealed outcomes")
    source_hashes = contract["sources"]
    require("sft_onepass.py" in source_hashes, "trainer source absent from manifest")
    for name, digest in source_hashes.items():
        require(sha256_file(path / "source" / name) == digest, f"source snapshot hash mismatch: {name}")
    checkpoint_digest = sha256_file(path / "final.pt")
    require((path / "final.pt.sha256").read_text().strip() == checkpoint_digest, "final checkpoint hash mismatch")

    order = jsonl(path / "dataset_order.jsonl")
    ids = [row["id"] for row in order]
    require(len(order) == len(set(ids)) == expected_examples, "wrong dataset size or duplicate IDs")
    require([r["position"] for r in order] == list(range(expected_examples)), "dataset order positions not contiguous")
    require(len({r["eligible_pool_index"] for r in order}) == expected_examples, "duplicate source row indices")
    require(digest_ids(ids) == dataset["order_sha256"], "dataset order hash mismatch")
    require(digest_ids(sorted(ids)) == dataset["dataset_sha256"], "dataset identity hash mismatch")
    counts = dataset["counts"]
    require(counts["selected_subset"] == expected_examples, "wrong declared subset size")
    require(counts["eligible_unique_disjoint"] - counts["eligible_not_selected"] == expected_examples,
            "eligible/subset count accounting mismatch")
    require(counts["eligible_before_dedup"] == counts["eligible_input"], "source eligibility does not match planner input")
    excluded = sum(counts[k] for k in ("excluded_ungradable", "excluded_codec_bytes",
                                     "excluded_answer_token_budget", "excluded_sequence_length"))
    require(counts["source_train_rows"] - excluded == counts["eligible_before_dedup"],
            "sequential source exclusions do not reconcile")
    require(counts["eligible_input"] - counts["excluded_heldout_overlap"]
            - counts["duplicate_question_rows"] - counts["conflicting_answer_questions"]
            == counts["eligible_unique_disjoint"], "deduplication/exclusion count accounting mismatch")

    metrics = jsonl(path / "metrics.jsonl")
    train = [r for r in metrics if r["kind"] == "train"]
    require([r["step"] for r in train] == list(range(1, expected_updates + 1)),
            "train metrics have missing/repeated/reordered optimizer steps")
    require(all(math.isfinite(r["loss"]) for r in train), "nonfinite training loss")
    bench = [r for r in metrics if r["kind"] == "bench_dev"]
    expected_benches = [0] + list(range(sft["eval_every"], expected_updates + 1, sft["eval_every"]))
    if expected_benches[-1] != expected_updates:
        expected_benches.append(expected_updates)
    require([r["step"] for r in bench] == expected_benches, "dev evaluation cadence/endpoints changed")
    require(all(r["kind"] in ("train", "bench_dev") for r in metrics), "unexpected metric kind")
    journal = jsonl(path / "optimizer_exposure.jsonl")
    require(len(journal) == expected_updates, "optimizer exposure journal length mismatch")
    exposures = 0
    cursor = 0
    for step, (entry, metric) in enumerate(zip(journal, train), 1):
        end = min(cursor + sft["batch"], expected_examples)
        require(entry["step"] == step and entry["start"] == cursor and entry["end"] == end,
                "journal steps/ranges repeated, missing, reordered or truncated")
        require(entry["count"] == end - cursor and entry["optimizer_updates"] == entry["backward_passes"] == 1,
                "journal has batch replay or wrong exposure")
        require(entry["ids_sha256"] == digest_ids(ids[cursor:end]), "journal batch ID hash mismatch")
        require(metric["examples"] == end and metric["batch_examples"] == end - cursor,
                "metric example exposure mismatch")
        require(entry["answer_token_exposures"] == metric["answer_targets"] > 0,
                "answer-token exposure journal/metric mismatch")
        exposures += entry["answer_token_exposures"]
        cursor = end
    require(cursor == expected_examples, "incomplete declared dataset pass")
    audit = json.loads((path / "exposure_audit.json").read_text())
    for key in ("dataset_examples", "optimizer_example_exposures", "unique_optimizer_examples"):
        require(audit[key] == expected_examples, f"end audit wrong {key}")
    require(audit["duplicate_optimizer_exposures"] == 0 and audit["dataset_passes"] == 1,
            "end audit admits duplicate exposure/additional passes")
    require(audit["optimizer_updates"] == expected_updates, "end audit optimizer count mismatch")
    require(audit["answer_token_optimizer_exposures"] == exposures, "end audit answer exposure mismatch")
    require(all(audit[key] == value for key, value in dataset.items()), "end audit dataset contract mismatch")
    trainability = json.loads((path / "trainability.json").read_text())
    require(audit["trainability"] == trainability, "trainability audit mismatch")
    require(sum(trainability["groups"].values()) == trainability["trainable_parameters"],
            "trainable group parameter totals mismatch")
    expected_groups = {"predictor_in", "predictor", "mu_proj"} if contract["arm"] == "latent" else {"body"}
    if contract["interface"] == "unfrozen":
        expected_groups |= {"embed", "encoder", "encoder_proj", "prototypes"} if contract["arm"] == "latent" else {"embed"}
    require(set(trainability["groups"]) == expected_groups, "wrong trainable groups")
    require(all(math.isfinite(train[0][f"{field}/{group}"])
                and train[0][f"{field}/{group}"] > 0
                for group in expected_groups for field in ("grad", "update")),
            "first-update gradient/parameter exposure missing")
    initial, dev_ids = endpoint(path, 0, bench[0], contract["arm"])
    final, final_ids = endpoint(path, expected_updates, bench[-1], contract["arm"])
    require(dev_ids == final_ids, "dev order changed across endpoints")
    require(digest_ids(dev_ids) == sft["dev_ids_sha256"], "dev IDs mismatch contract")
    require(not set(ids) & set(dev_ids), "training/evaluation dev overlap")
    files = ("manifest.json", "metrics.jsonl", "dataset_order.jsonl", "optimizer_exposure.jsonl",
             "exposure_audit.json", "trainability.json", "outcomes_dev_0000.jsonl",
             f"outcomes_dev_{expected_updates:04d}.jsonl")
    summary = {"run": str(path.resolve()), "contract": contract,
               "audits": {"passed": True, "unique_examples": len(ids), "optimizer_updates": expected_updates,
                          "answer_token_optimizer_exposures": exposures, "observed_dev_overlap": 0,
                          "full_raw_heldout_exclusion": "enforced by saved planner source/rule; raw heldout IDs not independently reconstructed here"},
               "initial": bench[0], "final": bench[-1],
               "train_first": train[0], "train_last": train[-1], "trainability": trainability,
               "input_sha256": {name: sha256_file(path / name) for name in files} | {"final.pt": checkpoint_digest}}
    return summary, initial, final, order, journal


def signed(rows, field):
    return {key: {**row, "reward": row[field]} for key, row in rows.items()}


def difference_rows(left, right, field="reward"):
    require(left.keys() == right.keys(), "different prompt keys in change scores")
    return {key: {**row, "reward": row[field] - right[key][field]} for key, row in left.items()}


def compare_signed(left, right, *, seed, draws):
    result = paired(left, right, seed=seed, draws=draws)
    result["positive_delta_prompts"] = result.pop("left_only_correct")
    result["negative_delta_prompts"] = result.pop("right_only_correct")
    return result


def precision_diagnostic(path, summaries, orders):
    """Bind saved numerical evidence to this comparison, without model execution."""
    data = json.loads(path.read_text())
    frozen, unfrozen = summaries["latent_frozen"], summaries["latent_unfrozen"]
    require(data["arm"] == "latent", "precision diagnostic has wrong arm")
    require(data["pretrain_sha256"] == frozen["contract"]["parents"]["pretrain"],
            "precision diagnostic parent differs from latent experiment")
    require(data["trainer_sha256"] == frozen["contract"]["sources"]["sft_onepass.py"],
            "precision diagnostic trainer source differs from experiment")
    count = frozen["contract"]["sft"]["batch"]
    ids = [row["id"] for row in orders["latent_frozen"][:count]]
    require(data["first_batch_prompt_ids"] == ids
            and data["first_batch_ids_sha256"] == digest_ids(ids),
            "precision diagnostic did not use the experiment's first batch")
    measurements, comparisons = data["measurements"], data["comparisons"]
    for interface, summary in (("frozen", frozen), ("unfrozen", unfrozen)):
        loss = measurements[f"bf16_compiled_{interface}_grad"]["production_full_tensor_loss"]
        require(loss == summary["train_first"]["loss"],
                "precision diagnostic does not exactly reproduce the initial production training loss")
    require(all(m["repeat_max_abs_difference"] == 0 for m in measurements.values()),
            "precision diagnostic deterministic repeats differ")
    states = data["model_state_hashes_before_equals_after"]
    require(len(states) == 4 and len(set(states.values())) == 1, "precision diagnostic model states differ")
    controls = ["strict_fp32_eager_frozen_grad__vs__strict_fp32_eager_unfrozen_grad",
                "bf16_eager_frozen_grad__vs__bf16_eager_unfrozen_grad",
                "bf16_compiled_frozen_nograd__vs__bf16_compiled_unfrozen_nograd"]
    require(all(comparisons[name]["max_absolute_logit_difference"] == 0 for name in controls),
            "precision diagnostic matched control outputs differ")
    compiled = comparisons["bf16_compiled_frozen_grad__vs__bf16_compiled_unfrozen_grad"]
    return {"input": str(path.resolve()), "input_sha256": sha256_file(path),
            "binding_audit": "same parent, trainer source and first-batch IDs; exact first production loss reproduced for each interface",
            "compiled_grad_comparison": compiled,
            "first_production_losses": {interface: measurements[f"bf16_compiled_{interface}_grad"]["production_full_tensor_loss"]
                                        for interface in ("frozen", "unfrozen")},
            "matched_controls_bitidentical": controls,
            "deterministic_repeats_identical": True, "recorded_model_state_hashes_identical_and_unchanged": states,
            "diagnostic_source_sha256": data["source_sha256"],
            "interpretation": "requires_grad-dependent compiled BF16 forward numerics confound the latent interface comparison; the specific kernel cause and effect on final outcomes are not isolated",
            "scope": "first training batch before any optimizer update; not a full dev evaluation and not evidence about efficacy",
            "future_control": "Consider identical requires_grad=True forward graphs with optimizer filtering and explicit clearing of non-optimized gradients; suggestion only, no additional training authorized or run here."}


def analyze(root, *, seed, draws, expected_examples=EXPECTED_EXAMPLES, expected_updates=EXPECTED_UPDATES):
    summaries, initial, final, orders, journals = {}, {}, {}, {}, {}
    for name, directory in RUN_NAMES.items():
        summaries[name], initial[name], final[name], orders[name], journals[name] = audit_run(
            root / directory, expected_examples=expected_examples, expected_updates=expected_updates)
        arm, interface = name.split("_")
        require(summaries[name]["contract"]["arm"] == arm
                and summaries[name]["contract"]["interface"] == interface, "run name/contract arm mismatch")
    first = next(iter(summaries))
    for name in summaries:
        a, b = summaries[first]["contract"], summaries[name]["contract"]
        require(a["data"] == b["data"] and a["dataset"] == b["dataset"], "dataset/data contracts differ across arms")
        require(a["sources"] == b["sources"], "source hashes differ across arms")
        require(orders[first] == orders[name], "dataset IDs/order/labels differ across arms")
        require(journals[first] == journals[name], "per-batch training exposure differs across arms")
        require({k: v for k, v in a["sft"].items() if k != "lr"}
                == {k: v for k, v in b["sft"].items() if k != "lr"},
                "SFT data/budget/evaluation settings differ across arms")
        require(initial[first].keys() == initial[name].keys(), "dev prompt keys differ across arms")
    for arm in ("latent", "token"):
        frozen, unfrozen = f"{arm}_frozen", f"{arm}_unfrozen"
        require(summaries[frozen]["contract"]["parents"] == summaries[unfrozen]["contract"]["parents"],
                "frozen/unfrozen do not share parent checkpoint")
        require(summaries[frozen]["contract"]["model"] == summaries[unfrozen]["contract"]["model"],
                "frozen/unfrozen model contracts differ")
        require(summaries[frozen]["contract"]["sft"]["lr"] == summaries[unfrozen]["contract"]["sft"]["lr"],
                "frozen/unfrozen learning rates differ")
        require(initial[frozen] == initial[unfrozen], "initial frozen/unfrozen outcomes differ")
        require(summaries[frozen]["initial"] == summaries[unfrozen]["initial"], "initial frozen/unfrozen bench metrics differ")

    effects, comparisons, bottleneck = {}, {}, {}
    for name in summaries:
        effects[name] = paired(final[name], initial[name], seed=seed, draws=draws)
        if name.startswith("latent"):
            zero = {key: {**row, "reward": 0.0} for key, row in initial[name].items()}
            initial_gap = difference_rows(signed(initial[name], "bottleneck_reward"), initial[name])
            final_gap = difference_rows(signed(final[name], "bottleneck_reward"), final[name])
            bottleneck[name] = {
                "definition": "bottleneck accuracy minus mean-latent accuracy; positive favors token re-encoding",
                "initial_gap": compare_signed(initial_gap, zero, seed=seed, draws=draws),
                "final_gap": compare_signed(final_gap, zero, seed=seed, draws=draws),
                "gap_change": compare_signed(final_gap, initial_gap, seed=seed, draws=draws),
            }
    for arm in ("latent", "token"):
        frozen, unfrozen = f"{arm}_frozen", f"{arm}_unfrozen"
        comparisons[arm] = {
            "initial_unfrozen_minus_frozen": paired(initial[unfrozen], initial[frozen], seed=seed, draws=draws),
            "final_unfrozen_minus_frozen": paired(final[unfrozen], final[frozen], seed=seed, draws=draws),
            "gain_unfrozen_minus_frozen": compare_signed(
                difference_rows(final[unfrozen], initial[unfrozen]),
                difference_rows(final[frozen], initial[frozen]), seed=seed, draws=draws),
        }
    precision_path = root / "ljepa_onepass_latent_precision_20261026" / "precision.json"
    numerical = precision_diagnostic(precision_path, summaries, orders) if precision_path.is_file() else None
    return {"schema": "latent_jepa_onepass_analysis/v1", "bootstrap_seed": seed, "bootstrap_draws": draws,
            "analysis_source_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                                       ("analyze_latent_jepa_onepass.py", "analyze_latent_jepa_posttraining.py")},
            "runs": summaries, "cross_arm_audit": "passed: identical training IDs/order/labels/exposure and data/source/budget/dev contracts; identical within-modality learning rates and initial outcomes/metrics",
            "final_minus_initial": effects, "interface_comparisons": comparisons,
            "latent_bottleneck": bottleneck, "numerical_diagnostic": numerical,
            "limits": ["Dev-set empirical comparison from one training seed; intervals exclude training-seed uncertainty.",
                       "Stratified intervals hold observed tasks fixed; hierarchical intervals resample tasks and then prompts.",
                       "Fixed final update evaluated; no best-checkpoint selection or sealed-set evaluation.",
                       "One pass through a declared 64k subset, not through the complete eligible source dataset.",
                       "Teacher-forced answer CE and prototype-softmax KL are diagnostics; latent softmax KL is not hard-decoded Gaussian policy KL.",
                       "No BPB measurement or pretraining/SOTA claim follows from these answer-accuracy results.",
                       "Learning rates are matched within each frozen/unfrozen modality pair, not across modalities; optimization distance is not matched.",
                       *(["Measured requires_grad-dependent compiled BF16 numerics make the latent interface effect causally ambiguous; matching no-grad initial evals does not establish matching training forwards."] if numerical else []),
                       "Raw dev/sealed exclusion is enforced by the archived planner; this analysis independently checks overlap with saved evaluation dev IDs only."]}


def pp(value):
    return f"{100 * value:+.2f}"


def interval_text(interval):
    return "[" + ", ".join(pp(v) for v in interval) + "]"


def render_precision(diagnostic):
    comparison = diagnostic["compiled_grad_comparison"]
    losses = diagnostic["first_production_losses"]
    return "\n".join([
        "## Numerical qualification of the latent interface comparison", "",
        "The saved precision diagnostic reproduces different compiled BF16 training forwards at identical starting weights when the interface's requires_grad settings differ. Matching no-grad initial dev outcomes therefore did not establish matching training numerics. The one-prompt final latent difference cannot be cleanly attributed to unfreezing; its paired intervals already include zero.", "",
        f"On the identical first training batch, before any optimizer update, production CE is {losses['frozen']:.11f} frozen versus {losses['unfrozen']:.11f} unfrozen, exactly reproducing the training records. There is {comparison['different_argmax_tokens']} answer-token argmax difference among {comparison['answer_tokens']} answer tokens (batch row {', '.join(map(str, comparison['affected_prompt_ids']))}). Mean teacher-forced softmax KL is {comparison['mean_teacher_forced_softmax_kl']:.8f}; logit RMS difference is {comparison['rms_logit_difference']:.6f}.", "",
        "Strict FP32 eager and BF16 eager frozen/unfrozen grad-enabled outputs are bit-identical; compiled BF16 frozen/unfrozen no-grad outputs are also bit-identical. All recorded deterministic repeats match, and recorded model state hashes are identical and unchanged. This isolates requires_grad-dependent compiled numerical paths in this diagnostic, without isolating a particular kernel or measuring how much final accuracy they changed. This is first-batch teacher-forced evidence, not a full dev evaluation or a new training result.", "",
        "A future control could keep identical grad-enabled forward graphs in both interfaces and freeze parameters through optimizer filtering, while clearing excluded gradients explicitly. This is a proposal only; no new training pass was performed for this addendum. The earlier experiments used different precision/evaluation settings, so their scores should not be mixed with these endpoints.", "",
        f"Diagnostic input: `{diagnostic['input']}`. SHA-256: `{diagnostic['input_sha256']}`. The analyzer binds its parent, trainer source, first-batch IDs and losses to the completed runs.", "",
    ])


def render(result):
    lines = ["# One-pass frozen/unfrozen SFT comparison", "",
             "All four completed runs passed the saved-artifact audit: 64,000 distinct training IDs, one pass, exactly 1000 optimizer updates, identical ordered data and answer-token exposure, and matching source/data/dev contracts. Initial frozen/unfrozen outcomes, metrics and learning rates match within each modality.", "",
             "These are fixed-final-update dev results for one training seed. The subset is not a full-source-dataset epoch. Historical runs with replacement are not one-pass baselines.", "",
             *([render_precision(result["numerical_diagnostic"])] if result.get("numerical_diagnostic") else []),
             "| Arm | Initial % | Final % | Change pp | Prompt CI95 pp | Task + prompt CI95 pp | Heldout CE initial → final |",
             "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    for name, summary in result["runs"].items():
        effect = result["final_minus_initial"][name]
        initial, final = summary["initial"], summary["final"]
        lines.append(f"| {name} | {100*initial['accuracy']:.2f} | {100*final['accuracy']:.2f} | {pp(effect['difference'])} | {interval_text(effect['stratified_prompt_ci95'])} | {interval_text(effect['hierarchical_task_prompt_ci95'])} | {initial['teacher_forced_answer_ce']:.4f} → {final['teacher_forced_answer_ce']:.4f} |")
    lines += ["", "Positive interface differences favor unfreezing. Both uncertainty estimates preserve prompt pairing; the first resamples prompts within each observed task, and the second also resamples tasks.", "",
              "| Modality | Unfrozen minus frozen, final pp | Prompt CI95 pp | Task + prompt CI95 pp | Difference in gains pp |",
              "| --- | ---: | --- | --- | ---: |"]
    for arm, comparisons in result["interface_comparisons"].items():
        effect = comparisons["final_unfrozen_minus_frozen"]
        lines.append(f"| {arm} | {pp(effect['difference'])} | {interval_text(effect['stratified_prompt_ci95'])} | {interval_text(effect['hierarchical_task_prompt_ci95'])} | {pp(comparisons['gain_unfrozen_minus_frozen']['difference'])} |")
    lines += ["", "The latent bottleneck gap is bottleneck accuracy minus mean-latent accuracy. Positive favors replacing predicted latents with token re-encodings.", "",
              "| Latent interface | Initial gap pp | Final gap pp | Gap change pp | Task + prompt CI95 pp for change |",
              "| --- | ---: | ---: | ---: | --- |"]
    for name, gaps in result["latent_bottleneck"].items():
        change = gaps["gap_change"]
        lines.append(f"| {name} | {pp(gaps['initial_gap']['difference'])} | {pp(gaps['final_gap']['difference'])} | {pp(change['difference'])} | {interval_text(change['hierarchical_task_prompt_ci95'])} |")
    lines += ["", "The JSON includes per-task paired changes, first-step gradient/update evidence, heldout CE, trainability counts, softmax drift diagnostics, source hashes and exact input hashes. No checkpoint was selected from the dev curve. Confidence intervals do not establish robustness across training seeds or unseen task distributions.", "", "## Limits", "",
              *[f"- {limit}" for limit in result["limits"]], "", "## Run artifacts", "",
              *[f"- {name}: `{r['run']}`" for name, r in result["runs"].items()], ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--refresh-precision", action="store_true",
                        help="preserve this analysis's first report, then incorporate the saved numerical diagnostic")
    args = parser.parse_args(argv)
    require(args.bootstrap_draws >= 1000, "use at least 1000 bootstrap draws")
    output = args.runs_root / "ljepa_onepass_analysis_20261026"
    if args.refresh_precision:
        require(output.is_dir(), "precision refresh requires an existing analysis report")
        require(not (output / "before_precision").exists(), "precision refresh already applied")
    else:
        require(not output.exists(), "analysis output already exists; preserve completed reports")
    # No output directory is created until all four runs and comparisons pass.
    result = analyze(args.runs_root, seed=args.seed, draws=args.bootstrap_draws)
    if args.refresh_precision:
        require(result["numerical_diagnostic"] is not None, "saved numerical diagnostic missing")
        original = json.loads((output / "analysis.json").read_text())
        require(original["runs"] == result["runs"], "completed-run inputs changed since original analysis")
        backup = output / "before_precision"
        backup.mkdir(exist_ok=False)
        for name in ("analysis.json", "report.md"):
            shutil.copy2(output / name, backup / name)
        (output / "precision_addendum.md").write_text(render_precision(result["numerical_diagnostic"]))
    else:
        output.mkdir(parents=False, exist_ok=False)
    (output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "report.md").write_text(render(result))
    print(output / "report.md")


if __name__ == "__main__":
    main()
