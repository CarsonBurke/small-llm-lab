#!/usr/bin/env python3
"""Diagnose a completed latent-JEPA gate from immutable JSON records; no models.

This describes the registered decision and additional paired controls. It does
not issue a replacement gate decision or estimate unrecorded baseline rates.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def mean_se_by_prompt(values):
    """Equal weight per prompt after averaging its correlated prefixes."""
    clusters = defaultdict(list)
    for prompt, value in values:
        clusters[prompt].append(value)
    means = [statistics.mean(v) for v in clusters.values()]
    return {
        "prompts": len(means),
        "mean": statistics.mean(means),
        "se": statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else None,
    }


def predicates(stats):
    return {
        "gold_gain_lower95_positive": stats["grad_gain_lower95"] > 0,
        "gold_vs_random_above_2se": stats["vs_random"] > 2 * stats["vs_random_se"],
        "gold_vs_wrong_above_2se": stats["vs_wrong"] > 2 * stats["vs_wrong_se"],
        "wrong_own_gain_lower95_positive": stats["wrong_dir_own_gain_lower95"] > 0,
        "within_prefix_rank_lower95_positive": stats["spearman_within_lower95"] > 0,
    }


def analyze(gate_dir):
    gate_path = gate_dir / "gate.json"
    records_path = gate_dir / "gate_records.jsonl"
    gate = json.loads(gate_path.read_text())
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    by = defaultdict(dict)
    for row in records:
        key = (row["prompt"], row["role"], row["t"], row["eps"])
        if row["dir"] in by[key]:
            raise ValueError(f"duplicate direction for {key}: {row['dir']}")
        for name in ("d_reach", "d_reach_wrong"):
            if not -1 <= row[name] <= 1:
                raise ValueError(f"invalid reach delta: {row}")
        by[key][row["dir"]] = row
    if not by:
        raise ValueError("gate records are empty")

    decisions = {}
    for name in ("all", "unreached"):
        checks = predicates(gate[name])
        if all(checks.values()) != gate[name]["pass"]:
            raise ValueError(f"registered predicate mismatch: {name}")
        eligible = [(key, rows) for key, rows in by.items()
                    if name == "all" or (rows["grad"]["base_reach"] == 0
                                          and rows["grad"]["recoverable"])]
        wrong_eligible = [(key, rows) for key, rows in eligible if "wrong" in rows]
        against_random = mean_se_by_prompt([
            (key[0], rows["grad"]["d_reach"] - statistics.mean(
                r["d_reach"] for direction, r in rows.items() if direction.startswith("rand")))
            for key, rows in eligible])
        against_wrong = mean_se_by_prompt([
            (key[0], rows["grad"]["d_reach"] - rows["wrong"]["d_reach"])
            for key, rows in wrong_eligible])
        recomputed = {
            "n": len(eligible), "wrong_n": len(wrong_eligible),
            "prompts": len({key[0] for key, _ in eligible}),
            "grad_gain": statistics.mean(rows["grad"]["d_reach"] for _, rows in eligible),
            "vs_random": against_random["mean"], "vs_random_se": against_random["se"],
            "vs_wrong": against_wrong["mean"], "vs_wrong_se": against_wrong["se"],
            "wrong_dir_own_gain": statistics.mean(rows["wrong"]["d_reach_wrong"]
                                                   for _, rows in wrong_eligible),
        }
        for key, value in recomputed.items():
            # The gate used fp32 reductions; metadata arithmetic here uses double.
            if not math.isclose(value, gate[name][key], rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"record/statistic mismatch for {name}/{key}: {value} vs {gate[name][key]}")
        decisions[name] = {"predicates": checks, "reported_statistics": gate[name],
                           "statistics_recomputed_from_records": recomputed}
    if (decisions["all"]["reported_statistics"]["pass"]
            and decisions["unreached"]["reported_statistics"]["pass"]) != gate["pass"]:
        raise ValueError("overall registered predicate mismatch")

    eps_stats = []
    for eps in sorted({k[3] for k in by}):
        entries = [(k, v) for k, v in by.items() if k[3] == eps]
        directions = {}
        for direction in sorted({d for _, v in entries for d in v}):
            rows = [(k, v[direction]) for k, v in entries if direction in v]
            directions[direction] = {
                "prefixes": len(rows),
                "gold_reach_delta_prefix_mean": statistics.mean(r["d_reach"] for _, r in rows),
                "wrong_reach_delta_prefix_mean": statistics.mean(r["d_reach_wrong"] for _, r in rows),
                "gold_critic_probability_delta_prefix_mean": statistics.mean(r["d_p"] for _, r in rows),
            }
        paired = []
        for key, directions_at_prefix in entries:
            random = [r["d_reach_wrong"] for d, r in directions_at_prefix.items() if d.startswith("rand")]
            if "wrong" not in directions_at_prefix or not random:
                raise ValueError(f"missing matched wrong/random controls: {key}")
            paired.append((key[0], directions_at_prefix["wrong"]["d_reach_wrong"] - statistics.mean(random)))
        eps_stats.append({"eps": eps, "prefixes": len(entries), "directions": directions,
                          "wrong_own_vs_random_prompt_mean": mean_se_by_prompt(paired)})

    prefixes = defaultdict(list)
    for key, directions in by.items():
        prefixes[key[:3]].extend(directions.values())
    saturated = []
    lower_bounds = []
    for key, rows in sorted(prefixes.items()):
        # d = w1 - w0 and 0 <= w1 <= 1 imply w0 >= -d.
        lower = max(0.0, -min(r["d_reach_wrong"] for r in rows))
        lower_bounds.append(lower)
        if lower == 1:
            saturated.append({"prompt": key[0], "role": key[1], "t": key[2]})
    result = {
        "inputs": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (gate_path, records_path)},
        "counts": {"records": len(records), "prompts": len({k[0] for k in prefixes}),
                   "distinct_prefixes": len(prefixes), "prefix_eps_conditions": len(by),
                   "directions": dict(Counter(r["dir"] for r in records))},
        "registered_gate_pass": gate["pass"], "registered_decisions": decisions,
        "by_eps": eps_stats,
        "provable_saturation": {
            "wrong_baseline_reach_one_prefixes_at_least": len(saturated),
            "distinct_prefixes": len(prefixes),
            "fraction_at_least": len(saturated) / len(prefixes),
            "mean_wrong_baseline_reach_lower_bound": statistics.mean(lower_bounds),
            "prefixes": saturated,
            "proof": "For each intervention d=w1-w0 with empirical w1>=0, empirical w0>=-d. An observed d=-1 proves the measured baseline w0=1, not population probability one.",
        },
        "limits": [
            "Descriptive post-hoc analysis, not a replacement decision or independent confirmation.",
            "Directions, roles and eps conditions share prefixes/prompts. SEs average paired contrasts within each prompt before taking a prompt-level SE; eps comparisons are correlated.",
            "gate.json confidence bounds are reported unchanged; counts, gains and prompt-clustered control contrasts/SEs are recomputed from records, but the bootstrap implementation is not rerun.",
            "The records omit wrong-answer identity, baseline wrong reach, and wrong-answer critic probability changes; saturation is a lower bound and the mechanism remains unproven.",
            "These local action interventions do not establish learning under parameter updates or performance of an unfrozen encoder/decoder.",
        ],
    }
    return result


def report(result):
    counts, saturation = result["counts"], result["provable_saturation"]
    lines = [
        "# Completed latent-JEPA critic gate diagnosis",
        "",
        "The registered gate failed and pathwise RL remains blocked. Gold-directed interventions show useful local signal, but the required controls did not all pass.",
        "",
        f"The records contain {counts['records']} interventions across {counts['prompts']} prompts, {counts['distinct_prefixes']} distinct prompt/role/slot prefixes and {counts['prefix_eps_conditions']} prefix/eps conditions. These are correlated observations, not independent trials.",
        "",
        "| Registered subset | Predicate | Result |",
        "| --- | --- | --- |",
    ]
    for subset, decision in result["registered_decisions"].items():
        for name, passed in decision["predicates"].items():
            lines.append(f"| {subset} | {name} | {'pass' if passed else 'FAIL'} |")
    all_stats = result["registered_decisions"]["all"]["reported_statistics"]
    lines += [
        "",
        f"Across all prefixes, gold gain was {all_stats['grad_gain']:.5f} (95% lower bound {all_stats['grad_gain_lower95']:.5f}). Its advantage over random directions was {all_stats['vs_random']:.5f}, below twice its prompt-clustered SE ({all_stats['vs_random_se']:.5f}). Its advantage over the wrong-answer direction was {all_stats['vs_wrong']:.5f}, also below twice its SE ({all_stats['vs_wrong_se']:.5f}). The wrong-answer direction's own gain was {all_stats['wrong_dir_own_gain']:.5f}, with lower bound {all_stats['wrong_dir_own_gain_lower95']:.5f}.",
        "",
        "The wrong-answer direction preserved its own answer better than random perturbations, although its absolute own-answer gain was negative:",
        "",
        "| eps | Wrong-direction own gain, prefix mean | Wrong minus random, prompt mean | Prompt SE | Prompts |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in result["by_eps"]:
        paired = row["wrong_own_vs_random_prompt_mean"]
        own = row["directions"]["wrong"]["wrong_reach_delta_prefix_mean"]
        lines.append(f"| {row['eps']:g} | {own:.5f} | {paired['mean']:.5f} | {paired['se']:.5f} | {paired['prompts']} |")
    lines += [
        "",
        f"At least {saturation['wrong_baseline_reach_one_prefixes_at_least']}/{saturation['distinct_prefixes']} distinct prefixes ({saturation['fraction_at_least']:.1%}) already had empirical wrong-answer baseline reach 1 (32/32 continuations). This follows from interventions with own-answer delta −1: since delta = new reach − baseline reach and both measured rates lie in [0,1], the measured baseline must be 1. Such prefixes cannot have positive measured own-answer gain against this baseline draw. This count is a lower bound because unchanged saturated prefixes cannot be identified from deltas alone. It does not establish population reach probability one.",
        "",
        "Mode saturation and perturbation damage are plausible contributors to the failed own-answer control. The recorded relative preservation supports that hypothesis; it does not establish that the critic's wrong-answer gradient matches the true reach gradient. The records omit the selected wrong answer, its baseline reach and its predicted probability change. A follow-up diagnostic should record these, along with token changes, gradient/direction norms and common-random-number baseline/intervention counts. Keep the original failed gate immutable; discuss any revised decision rule before using it.",
        "",
        "For the next one-pass SFT comparison, fully trainable means gradients through the current encoder and decoder. The historical `load_grader()` clones frozen prototypes, and the historical SFT gold encoding uses `no_grad`; both must be replaced in the new trainable path. A prototype decoder must reference the actor's actual prototype parameter. The token control must train its tied embedding/output table. Keep batches and data order identical between frozen/unfrozen arms, with one backward and one optimizer update per batch and no retry/replay. Audit unique IDs/questions and heldout separation. The existing 2,126,367-example eligible pool requires 33,225 updates at batch64; a smaller declared subset is not a full-dataset epoch.",
        "",
        "For future unfrozen critic RL, Gaussian latent KL alone does not constrain changes caused by the decoder or prompt representation. Prototype-softmax KL is only a surrogate for the hard-decoding rollout policy. Stale replay latents also do not calibrate a critic to the current encoder and decoder. Those problems remain outside this gate's evidence.",
        "",
        "## Limits",
        "",
        *[f"- {limit}" for limit in result["limits"]],
        "",
        "## Input hashes",
        "",
        *[f"- `{path}`: `{digest}`" for path, digest in result["inputs"].items()],
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.resolve() == args.gate_dir.resolve():
        parser.error("analysis destination must differ from the immutable gate directory")
    result = analyze(args.gate_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out_dir / "report.md").write_text(report(result))
    print(json.dumps({"registered_gate_pass": result["registered_gate_pass"],
                      "counts": result["counts"], "out_dir": str(args.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
