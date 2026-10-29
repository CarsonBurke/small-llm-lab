"""Audit saved post-training outcomes without loading or executing a model.

Initial benches saved task aggregates and four example rows, not full prompt
outcomes. Initial-to-final prompt uncertainty therefore cannot be reconstructed
from these files. Final-to-final comparisons pair by (module, question, target).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


RUN_NAMES = {
    "latent_score": "ljepa_rl_bpe_latent_score_90k_s0.05_v1_20261026",
    "latent_sft": "ljepa_rl_bpe_latent_sft_90k_s0.05_v1_20261026",
    "token_score": "ljepa_rl_bpe_token_score_90k_t0.5_v1_20261026",
    "token_sft": "ljepa_rl_bpe_token_sft_90k_t0.5_v1_20261026",
}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def keyed(rows):
    result = {}
    for row in rows:
        key = row["module"], row["question"], row["target"]
        if key in result:
            raise ValueError(f"duplicate prompt key: {key}")
        if row["reward"] not in (0, 1):
            raise ValueError(f"nonbinary exact-match reward: {key}")
        result[key] = row
    return result


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def paired(left, right, *, seed=0, draws=10000):
    """left minus right; keep all outcomes for a prompt paired in resampling.

    Stratified CI treats the observed modules as fixed and resamples prompts
    within each. Hierarchical CI resamples modules, then prompts within module.
    Neither interval includes training-seed uncertainty (one run per arm).
    """
    if left.keys() != right.keys():
        raise ValueError("paired comparison has different prompt keys")
    modules = sorted({key[0] for key in left})
    deltas = [np.array([left[k]["reward"] - right[k]["reward"]
                        for k in sorted(left) if k[0] == module], dtype=float) for module in modules]
    sizes = [len(d) for d in deltas]
    if len(set(sizes)) != 1:
        raise ValueError("this macro benchmark expects equal prompts per module")
    rng = np.random.default_rng(seed)
    per_module = np.stack([d[rng.integers(len(d), size=(draws, len(d)))].mean(1) for d in deltas], 1)
    task_indices = rng.integers(len(modules), size=(draws, len(modules)))
    # Repeated selections of a module receive independent within-module draws.
    prompt_indices = rng.integers(sizes[0], size=(draws, len(modules), sizes[0]))
    hierarchical = np.stack(deltas)[task_indices[..., None], prompt_indices].mean((1, 2))
    flat = np.concatenate(deltas)
    return {
        "difference": float(flat.mean()), "n_prompts": len(flat), "n_modules": len(modules),
        "left_only_correct": int((flat > 0).sum()), "right_only_correct": int((flat < 0).sum()),
        "tied": int((flat == 0).sum()),
        "stratified_prompt_ci95": interval(per_module.mean(1)),
        "hierarchical_task_prompt_ci95": interval(hierarchical),
        "per_module_difference": {m: float(d.mean()) for m, d in zip(modules, deltas)},
    }


def run_summary(path, *, seed, draws):
    manifest = json.loads((path / "manifest.json").read_text())
    contract = manifest["contract"]
    metrics = jsonl(path / "metrics.jsonl")
    benches = [r for r in metrics if r["kind"] == "bench_dev"]
    initial, final = benches[0], benches[-1]
    if initial["step"] != 0 or final["step"] != contract["rl"]["iters"]:
        raise ValueError(f"{path}: missing preregistered endpoints")
    latent = contract["arm"] == "latent"
    prefix = "free_mean" if latent else "greedy"
    module_prefix = prefix + "_module/"
    before = {k[len(module_prefix):]: v for k, v in initial.items() if k.startswith(module_prefix)}
    after = {k[len(module_prefix):]: v for k, v in final.items() if k.startswith(module_prefix)}
    dev = keyed(jsonl(path / "outcomes_dev.jsonl"))
    sealed = keyed(jsonl(path / "outcomes_sealed.jsonl"))
    counts = Counter(k[0] for k in dev)
    if before.keys() != after.keys() or set(counts) != set(before):
        raise ValueError(f"{path}: task mismatch")
    for module in before:
        observed = np.mean([r["reward"] for k, r in dev.items() if k[0] == module])
        if not np.isclose(observed, after[module], atol=1e-7):
            raise ValueError(f"{path}: final saved outcomes disagree with bench metrics")
    modules = sorted(before)
    delta = np.array([after[m] - before[m] for m in modules])
    rng = np.random.default_rng(seed)
    # Only task means are available at the initial endpoint. This is explicitly
    # not a prompt-paired bootstrap and omits within-task endpoint uncertainty.
    task_bootstrap = delta[rng.integers(len(delta), size=(draws, len(delta)))].mean(1)
    train = [r for r in metrics if r["kind"] == "train"]
    intervals = np.diff([0] + [r["step"] for r in train])
    accepted_steps = sum(float(r["epochs"]) * n for r, n in zip(train, intervals))
    config = contract["rl"]
    initial_samples = [r for r in jsonl(path / "samples.jsonl")
                       if r["step"] == 0 and r.get("split") == "dev" and r.get("panel") == prefix]
    result = {
        "run": str(path.resolve()), "experiment_class": "NON-ONEPASS; with-replacement prompts and minibatch reuse",
        "initial_accuracy": initial[prefix + "/accuracy"], "final_accuracy": final[prefix + "/accuracy"],
        "difference": final[prefix + "/accuracy"] - initial[prefix + "/accuracy"],
        "initial_final_prompt_pairing_available": False, "initial_example_rows_saved": len(initial_samples),
        "initial_final_task_resampling_only_ci95": interval(task_bootstrap),
        "task_ci_limitation": "Only 18 observed task means; omits within-task prompt uncertainty and training-seed uncertainty.",
        "n_prompts": len(dev), "n_modules": len(counts), "prompts_per_module": dict(sorted(counts.items())),
        "per_module": {m: {"n": counts[m], "initial": before[m], "final": after[m],
                           "difference": after[m] - before[m]} for m in modules},
        "exposure": {"iterations": config["iters"], "prompt_presentations": config["iters"] * config["prompts"],
                     "sampled_completions": config["iters"] * config["prompts"] * config["group"],
                     "accepted_optimizer_steps": round(accepted_steps),
                     "accepted_prompt_optimizer_exposures": round(accepted_steps * config["prompts"]),
                     "training_prompt_ids_logged": False, "training_unique_examples_and_duplicates": "unknown",
                     "eligible_train_pool": contract["rl_pool"]["train_size"]},
        "final_dev_null_fraction": np.mean([r["answer"] is None for r in dev.values()]),
        "final_sealed_descriptive_accuracy": np.mean([r["reward"] for r in sealed.values()]),
        "final_sealed_n": len(sealed),
        "train_first_log": {k: v for k, v in train[0].items() if k in ("reward", "signal", "null_answer", "kl", "length")},
        "train_last_log": {k: v for k, v in train[-1].items() if k in ("reward", "signal", "null_answer", "kl", "length")},
        "source_sha256": {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                          for name in ("manifest.json", "metrics.jsonl", "outcomes_dev.jsonl", "outcomes_sealed.jsonl")},
    }
    return result, dev, sealed


def pp(value):
    return f"{100 * value:+.2f}"


def attach_initial_reconstruction(result, outcomes, directory, *, seed, draws):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["schema"] != "latent_jepa_initial_reconstruction/v1"
            or manifest["optimizer_updates"] != 0 or manifest["backward_passes"] != 0
            or manifest["sealed_evaluation"] is not False):
        raise ValueError("initial reconstruction is not a certified evaluation-only artifact")
    initial = {}
    for arm in ("latent", "token"):
        path = directory / f"{arm}_outcomes_dev.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["arms"][arm]["outcomes_sha256"]:
            raise ValueError("reconstructed outcomes differ from their bound hashes")
        initial[arm] = keyed(jsonl(path))
    comparisons = {}
    for name, summary in result["runs"].items():
        arm = name.split("_")[0]
        reconstruction = manifest["arms"][arm]
        old_path = Path(summary["run"])
        old_manifest = json.loads((old_path / "manifest.json").read_text())
        if (reconstruction["checkpoint_sha256"] != old_manifest["contract"]["parents"]["pretrain"]
                or manifest["source_sha256"] != old_manifest["contract"]["sources"]):
            raise ValueError("reconstructed parent/source differs from original experiment")
        for filename, digest in reconstruction["old_runs"][old_path.name].items():
            if digest != summary["source_sha256"][filename]:
                raise ValueError(f"old experiment artifact changed since reconstruction: {filename}")
        recovered_mean = np.mean([r["reward"] for r in initial[arm].values()])
        if not np.isclose(recovered_mean, summary["initial_accuracy"], rtol=0, atol=1e-7):
            raise ValueError("reconstructed initial accuracy differs from recorded initial metric")
        for module, values in summary["per_module"].items():
            recovered = [row["reward"] for key, row in initial[arm].items() if key[0] == module]
            if len(recovered) != values["n"] or not np.isclose(np.mean(recovered), values["initial"], rtol=0, atol=1e-7):
                raise ValueError("reconstructed task counts/accuracy differ from initial metrics")
        comparisons[name] = paired(outcomes[name], initial[arm], seed=seed, draws=draws)
        summary["initial_final_prompt_pairing_available"] = True
        summary["initial_outcome_provenance"] = "reconstructed from original frozen source and original parent; exact metric reproduction"
    result["initial_final_comparisons"] = comparisons
    result["initial_reconstruction"] = {"directory": str(directory.resolve()),
                                        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}


def comparison_table(comparisons):
    lines = ["| Comparison | Change pp | Prompt CI95 pp | Task + prompt CI95 pp | First-only / second-only correct |",
             "|---|---:|---|---|---:|"]
    for name, r in comparisons.items():
        lo, hi = r["stratified_prompt_ci95"]
        hlo, hhi = r["hierarchical_task_prompt_ci95"]
        lines.append(f"| {name} | {pp(r['difference'])} | [{pp(lo)}, {pp(hi)}] | [{pp(hlo)}, {pp(hhi)}] | {r['left_only_correct']} / {r['right_only_correct']} |")
    return lines


def render(result):
    lines = ["# Completed non-onepass post-training experiments", "",
             "These four experiments are historical NON-ONEPASS runs: 1000 batches of 64 prompts sampled with replacement, with up to four accepted actor updates per batch. They are not valid one-pass baselines. Completed artifacts were read without alteration.", "",
             "## Dev endpoints", "", "| Arm | Initial % | Final % | Change pp | Accepted updates |", "|---|---:|---:|---:|---:|"]
    for name, r in result["runs"].items():
        lines.append(f"| {name} | {100*r['initial_accuracy']:.2f} | {100*r['final_accuracy']:.2f} | {pp(r['difference'])} | {r['exposure']['accepted_optimizer_steps']} |")
    if "initial_final_comparisons" in result:
        lines += ["", "All arms use the same 576 dev prompt keys: 32 prompts in each of 18 modules. Initial full prompt outcomes were reconstructed in a new evaluation-only MLQ job using the exact original frozen source and original 90k parent checkpoints, fp32 with TF32, and the original full-batch dev panel. Every initial overall and task score reproduces the original metric, and all prompt keys match saved final outcomes. Original runs and the first analysis remain unchanged.", "",
                  "## Paired final minus reconstructed initial", "",
                  "Positive means improvement. Prompt intervals resample paired prompt outcomes within each of the 18 fixed tasks; hierarchical intervals also resample tasks. Neither includes training-seed uncertainty.", ""]
        lines += comparison_table(result["initial_final_comparisons"])
    else:
        lines += ["", "All arms use the same 576 dev prompt keys: 32 prompts in each of 18 modules. Initial full prompt outcomes were not saved: only task means and four example rows exist. Exact initial-to-final mean changes are available; prompt-paired initial-to-final confidence intervals are not. The JSON includes task-resampling-only intervals, explicitly excluding within-task uncertainty. No robust initial-to-final win is established here."]
    lines += ["",
              "## Paired final comparisons", "", "Positive means the first arm scores higher. Both intervals preserve prompt pairing; the first holds these 18 tasks fixed and resamples prompts within task. The second also resamples tasks. Neither includes training-seed uncertainty.", "",
              *comparison_table(result["dev_comparisons"])]
    lines += ["", "## Interpretation and limits", "",
              "The token score arm finishes 6.25 percentage points below its initial greedy dev score. Its last logged sampled train reward also falls (36.39% to 34.84%) and its group signal declines (0.0552 to 0.0249), while KL remains near the intended scale. This is consistent with deterioration under this update recipe; the saved telemetry does not isolate a cause. Greedy held-out accuracy and sampled training reward are different quantities. No claim that policy gradients are intrinsically worse follows from this single recipe and seed.", "",
              "The latent score and SFT endpoint gains are small. Their final paired difference is shown above; a latent SFT advantage over score is not established by the observed point estimates alone. The token SFT arm ends near its initial score after substantial intermediate variation. Endpoints are the preregistered final iteration; no checkpoint was chosen from the dev curve.", "",
              "Each arm presented 64,000 prompts and generated 512,000 exploratory completions. SFT nevertheless trained on gold labels, not those sampled answers, and reused each batch for multiple optimizer steps. Accepted update counts differ because KL retries/undoes differ. Training prompt IDs were not logged, so unique training counts and duplicates cannot be certified. Label exposure, actor updates, and sampled-completion cost must not be conflated.", "",
              "Encoder/decoder were frozen in the latent arms; the token tied embedding/head was frozen. This comparison does not answer whether a fully trainable model is a better practical post-training baseline. Per-task outcomes and exposure details are in analysis.json.", "",
              "## Final sealed results (descriptive only)", "", "Sealed results are included to describe these completed runs; they are not used to choose the next arm or tune settings.", "", "| Arm | Final sealed % | Prompts |", "|---|---:|---:|"]
    for name, r in result["runs"].items():
        lines.append(f"| {name} | {100*r['final_sealed_descriptive_accuracy']:.2f} | {r['final_sealed_n']} |")
    lines += ["", "## Dev task breakdown", "", "Values are final minus initial percentage points, from saved task aggregates.", "",
              "| Module | Latent score | Latent SFT | Token score | Token SFT |", "|---|---:|---:|---:|---:|"]
    for module in next(iter(result["runs"].values()))["per_module"]:
        changes = [pp(r["per_module"][module]["difference"]) for r in result["runs"].values()]
        lines.append(f"| {module} | " + " | ".join(changes) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-reconstruction", type=Path,
                        help="certified original-source evaluation for full paired initial/final intervals")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261026)
    args = parser.parse_args(argv)
    if args.bootstrap_draws < 1000:
        parser.error("use at least 1000 bootstrap draws")
    if args.output.exists():
        parser.error("output must be a new directory; preserve earlier analysis artifacts")
    summaries, outcomes = {}, {}
    for name, directory in RUN_NAMES.items():
        summaries[name], outcomes[name], _ = run_summary(args.runs_root / directory, seed=args.seed, draws=args.bootstrap_draws)
    reference = next(iter(outcomes.values())).keys()
    if any(rows.keys() != reference for rows in outcomes.values()):
        raise ValueError("arms do not share identical final dev keys")
    comparisons = {}
    for a, b in [("latent_sft", "latent_score"), ("token_sft", "token_score")]:
        comparisons[f"{a} minus {b}"] = paired(outcomes[a], outcomes[b], seed=args.seed, draws=args.bootstrap_draws)
    result = {"schema": "latent_jepa_saved_posttraining_analysis/v1", "bootstrap_seed": args.seed,
              "bootstrap_draws": args.bootstrap_draws, "runs": summaries,
              "all_final_dev_prompt_keys_match": True, "dev_comparisons": comparisons}
    if args.initial_reconstruction:
        attach_initial_reconstruction(result, outcomes, args.initial_reconstruction,
                                       seed=args.seed, draws=args.bootstrap_draws)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "report.md").write_text(render(result))
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
