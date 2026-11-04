#!/usr/bin/env python3
"""Saved-record specificity redteam and exact scalar proxies; no model execution.

This never replaces the registered gate decision. Torch is used only to reproduce
the historical CPU bootstrap RNG, not to construct or execute neural models.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_latent_jepa_gate import predicates


def mean_se(values):
    clusters = defaultdict(list)
    for prompt, value in values:
        clusters[prompt].append(value)
    x = np.array([np.mean(v) for _, v in sorted(clusters.items())])
    return {"prompts": len(x), "mean": float(x.mean()),
            "se": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None}


def bootstrap_counts(prompts, draws):
    """Exact old torch.Generator(seed=0) resampling, aggregated per prompt."""
    import torch
    ids = np.unique(prompts)
    index = torch.randint(len(ids), (draws, len(ids)),
                          generator=torch.Generator().manual_seed(0)).numpy()
    counts = np.stack([np.bincount(row, minlength=len(ids)) for row in index]).astype(np.float64)
    return ids, counts


def bootstrap_mean(values, prompts, draws=2000):
    values, prompts = np.asarray(values), np.asarray(prompts)
    ids, counts = bootstrap_counts(prompts, draws)
    sums = np.array([values[prompts == p].sum() for p in ids])
    sizes = np.array([(prompts == p).sum() for p in ids])
    samples = (counts @ sums) / (counts @ sizes)
    return float(np.quantile(samples, .025))


def ranks(values):
    _, inverse, count = np.unique(values, return_inverse=True, return_counts=True)
    return (count.cumsum() - (count - 1) / 2 - 1)[inverse]


def ranking(groups, excluded=(), within=False, draws=1000):
    varied = []
    for key, rows in groups.items():
        rows = [r for r in rows if r["dir"] not in excluded]
        if len(rows) >= 2 and len({r["d_reach"] for r in rows}) > 1:
            varied.append((key, rows))
    if not varied:
        return {"varied_prefix_eps": 0, "rho": None, "lower95": None}
    flat = [r for _, rows in varied for r in rows]
    if within:
        x = np.concatenate([ranks([r["d_p"] for r in rows]) for _, rows in varied])
        y = np.concatenate([ranks([r["d_reach"] for r in rows]) for _, rows in varied])
    else:
        x, y = ranks([r["d_p"] for r in flat]), ranks([r["d_reach"] for r in flat])
    cursor = 0
    for _, rows in varied:
        sl = slice(cursor, cursor + len(rows))
        x[sl] -= x[sl].mean()
        y[sl] -= y[sl].mean()
        cursor += len(rows)
    denominator = math.sqrt(float(x @ x) * float(y @ y))
    prompts = np.array([r["prompt"] for r in flat])
    ids, counts = bootstrap_counts(prompts, draws)
    numerator = np.array([(x * y)[prompts == p].sum() for p in ids])
    x2 = np.array([(x * x)[prompts == p].sum() for p in ids])
    y2 = np.array([(y * y)[prompts == p].sum() for p in ids])
    samples = (counts @ numerator) / np.maximum(np.sqrt((counts @ x2) * (counts @ y2)), 1e-12)
    return {"varied_prefix_eps": len(varied), "records": len(flat), "prompts": len(ids),
            "rho": float(x @ y) / max(denominator, 1e-12),
            "lower95": float(np.quantile(samples, .025)),
            "rank_definition": "rank each prefix separately" if within else "global ranks, then center within prefix"}


def feasibility(rows):
    """Sharp box bounds on baseline gold/wrong rates from disjoint outcomes.

    For every recorded intervention: 0<=g0+dg, 0<=w0+dw and
    g0+w0+dg+dw<=1. No selection-draw base_reach is used as the measured g0.
    """
    lg = max(0., -min(r["d_reach"] for r in rows))
    lw = max(0., -min(r["d_reach_wrong"] for r in rows))
    total_upper = min(1., 1. - max(r["d_reach"] + r["d_reach_wrong"] for r in rows))
    ug = min(1., 1. - max(r["d_reach"] for r in rows), total_upper - lw)
    uw = min(1., 1. - max(r["d_reach_wrong"] for r in rows), total_upper - lg)
    if lg > ug + 1e-9 or lw > uw + 1e-9 or lg + lw > total_upper + 1e-9:
        raise ValueError("reach deltas cannot arise from disjoint gold/wrong events")
    return {"gold_lower": lg, "gold_upper": ug, "wrong_lower": lw, "wrong_upper": uw,
            "joint_sum_upper": total_upper,
            "both_exact": math.isclose(lg, ug) and math.isclose(lw, uw)}


def gaussian_region_proxy(mu=.01, half_width=.1, scale=.05, radius=.2):
    """Exact reach under a hard wrong-answer region plus Gaussian noise.

    A deliberately transparent counterexample, not a fitted explanation of data.
    Gold is the region's complement; critic equals the exact reach probability.
    """
    phi = lambda z: math.exp(-z*z/2) / math.sqrt(2*math.pi)
    cdf = lambda z: .5 * (1 + math.erf(z / math.sqrt(2)))
    wrong = lambda x: cdf((half_width-x)/scale) - cdf((-half_width-x)/scale)
    gradient = (phi((-half_width-mu)/scale) - phi((half_width-mu)/scale)) / scale
    direction = math.copysign(1., gradient)
    baseline = wrong(mu)
    small = radius / 100
    return {"mu": mu, "half_width": half_width, "noise_scale": scale, "radius": radius,
            "wrong_gradient": gradient, "baseline_wrong_reach": baseline,
            "tiny_wrong_directed_gain": wrong(mu + small*direction) - baseline,
            "finite_wrong_directed_gain": wrong(mu + radius*direction) - baseline,
            "finite_gold_directed_gold_gain": baseline - wrong(mu - radius*direction),
            "finite_wrong_directed_gold_gain": baseline - wrong(mu + radius*direction),
            "claim": "An exact critic's local gradient can fail fixed-radius own-gain/specificity because it overshoots a mode. This does not establish that the real critic is exact or that overshoot caused its failure."}


def grouped_rows(records):
    by = defaultdict(list)
    seen = set()
    for row in records:
        key = (row["prompt"], row["role"], row["t"], row["eps"])
        identity = (*key, row["dir"])
        if identity in seen:
            raise ValueError("duplicate intervention key")
        seen.add(identity)
        by[key].append(row)
    return dict(by)


def summary(groups):
    gradients, wrongs, contrast_random, contrast_wrong = [], [], [], []
    for key, rows in groups.items():
        directions = {r["dir"]: r for r in rows}
        grad, wrong = directions["grad"], directions["wrong"]
        random = [r["d_reach"] for r in rows if r["dir"].startswith("rand")]
        gradients.append((key[0], grad["d_reach"]))
        wrongs.append((key[0], wrong["d_reach_wrong"]))
        contrast_random.append((key[0], grad["d_reach"] - float(np.mean(random))))
        contrast_wrong.append((key[0], grad["d_reach"] - wrong["d_reach"]))
    gradient_values, prompt_ids = [v for _, v in gradients], [p for p, _ in gradients]
    wrong_values = [v for _, v in wrongs]
    random_stats, wrong_stats = mean_se(contrast_random), mean_se(contrast_wrong)
    rank = ranking(groups)
    result = {"n": len(groups), "prompts": len(set(prompt_ids)),
              "grad_gain": float(np.mean(gradient_values)),
              "grad_gain_lower95": bootstrap_mean(gradient_values, prompt_ids),
              "wrong_dir_own_gain": float(np.mean(wrong_values)),
              "wrong_dir_own_gain_lower95": bootstrap_mean(wrong_values, prompt_ids),
              "vs_random": random_stats["mean"], "vs_random_se": random_stats["se"],
              "vs_wrong": wrong_stats["mean"], "vs_wrong_se": wrong_stats["se"],
              "spearman_within": rank["rho"], "spearman_within_lower95": rank["lower95"]}
    result["predicates"] = predicates(result)
    result["pass"] = all(result["predicates"].values())
    return result


def analyze(gate_dir):
    records_path, gate_path = gate_dir/"gate_records.jsonl", gate_dir/"gate.json"
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    registered = json.loads(gate_path.read_text())
    manifest = json.loads((gate_dir/"manifest.json").read_text())["contract"]
    metrics_path = gate_dir/"metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line]
    evaluations = [r for r in metrics if r["kind"] == "eval"]
    train_logs = [r for r in metrics if r["kind"] == "train"]
    calibration = {"trajectory": evaluations, "train_logs": len(train_logs),
                   "all_logged_fresh_ce_finite": all(math.isfinite(r["fresh_ce"]) for r in train_logs),
                   "final_train": train_logs[-1], "final_eval": evaluations[-1],
                   "interpretation": "Value ranking improves and probabilities remain substantially underconfident; neither sufficient calibration nor derivative correctness follows from correlation. Finite logged CE does not rule out unobserved wrong-control codec failures."}
    continuations = manifest["gate"]["continuations"]
    for row in records:
        for key in ("d_reach", "d_reach_wrong", "base_reach"):
            value = row[key]
            if not math.isfinite(value) or not math.isclose(value*continuations, round(value*continuations)):
                raise ValueError("rates do not match saved continuation denominator")
        if not math.isfinite(row["d_p"]):
            raise ValueError("nonfinite predicted probability change")
    groups = grouped_rows(records)
    subsets = {"all": groups, "unreached": {k: v for k, v in groups.items()
               if v[0]["recoverable"] and v[0]["base_reach"] == 0}}
    recomputed = {}
    for subset, chosen in subsets.items():
        result = summary(chosen)
        for key in ("n", "prompts", "grad_gain", "grad_gain_lower95", "wrong_dir_own_gain",
                    "wrong_dir_own_gain_lower95", "vs_random", "vs_random_se", "vs_wrong", "vs_wrong_se",
                    "spearman_within", "spearman_within_lower95"):
            if not math.isclose(result[key], registered[subset][key], rel_tol=2e-5, abs_tol=2e-7):
                raise ValueError(f"registered {subset}/{key} mismatch: {result[key]} vs {registered[subset][key]}")
        if result["pass"] != registered[subset]["pass"]:
            raise ValueError("registered pass mismatch")
        recomputed[subset] = result
    if registered["pass"] or any(r["pass"] for r in recomputed.values()):
        raise ValueError("this analysis expects and preserves the failed registered gate")
    prefixes = defaultdict(list)
    for row in records:
        prefixes[(row["prompt"], row["role"], row["t"])].append(row)
    bounds = {key: feasibility(rows) for key, rows in prefixes.items()}
    sets = {
        "all": list(prefixes),
        "wrong_saturated": [k for k, b in bounds.items() if b["wrong_lower"] == 1],
        "wrong_provably_unsaturated": [k for k, b in bounds.items() if b["wrong_upper"] < 1],
        "wrong_exact_zero": [k for k, b in bounds.items() if b["wrong_upper"] == 0],
        "both_baseline_rates_exact": [k for k, b in bounds.items() if b["both_exact"]],
    }
    headroom = {}
    for name, keys in sets.items():
        rows = [r for key in keys for r in prefixes[key] if r["dir"] == "wrong"]
        paired = []
        for key in keys:
            for eps in sorted({r["eps"] for r in prefixes[key]}):
                rr = [r for r in prefixes[key] if r["eps"] == eps]
                own = next(r["d_reach_wrong"] for r in rr if r["dir"] == "wrong")
                random = np.mean([r["d_reach_wrong"] for r in rr if r["dir"].startswith("rand")])
                paired.append((key[0], own - float(random)))
        values = [r["d_reach_wrong"] for r in rows]
        headroom[name] = {"prefixes": len(keys), "prefix_eps_conditions": len(rows),
                          "wrong_own_prefix_mean": float(np.mean(values)),
                          "wrong_own_prompt_mean": mean_se([(r["prompt"], r["d_reach_wrong"]) for r in rows]),
                          "positive_zero_negative": {s: sum(1 for v in values if (v > 0 if s == "positive" else v < 0 if s == "negative" else v == 0)) for s in ("positive", "zero", "negative")},
                          "own_vs_random_prompt": mean_se(paired)}
    stratified = []
    for role in sorted({r["role"] for r in records}):
        for eps in sorted({r["eps"] for r in records}):
            for subset, chosen in subsets.items():
                rr = {k: v for k, v in chosen.items() if k[1] == role and k[3] == eps}
                grad = [next(r for r in v if r["dir"] == "grad") for v in rr.values()]
                own = [next(r for r in v if r["dir"] == "wrong") for v in rr.values()]
                stratified.append({"subset": subset, "role": role, "eps": eps, "prefixes": len(rr),
                                   "grad_gold_gain": mean_se([(r["prompt"], r["d_reach"]) for r in grad]),
                                   "wrong_own_gain": mean_se([(r["prompt"], r["d_reach_wrong"]) for r in own]),
                                   "grad_d_p_negative": sum(r["d_p"] < 0 for r in grad),
                                   "grad_d_p_zero": sum(r["d_p"] == 0 for r in grad),
                                   "grad_reach_positive": sum(r["d_reach"] > 0 for r in grad),
                                   "grad_reach_negative": sum(r["d_reach"] < 0 for r in grad)})
    rank_sensitivity = {}
    for subset, chosen in subsets.items():
        rank_sensitivity[subset] = {}
        for label, exclude in (("all_directions", ()), ("without_oracle", ("oracle",)),
                               ("grad_wrong_random_only", ("oracle", "mean")),
                               ("random_only", ("oracle", "mean", "grad", "wrong"))):
            rank_sensitivity[subset][label] = {"registered_rank_definition": ranking(chosen, exclude),
                                               "actual_within_prefix_ranks": ranking(chosen, exclude, within=True)}
    k, scale = manifest["config"]["latent_dim"], manifest["gate"]["scale"]
    geometry = [{"eps": eps, "radius": eps*math.sqrt(k)*scale,
                 "coordinate_noise_sd_lengths": eps*math.sqrt(k),
                 "hypothetical_gaussian_mean_shift_kl": eps*eps*k/2,
                 "ratio_to_rl_target_002_mean_shift_radius": eps*math.sqrt(k)/math.sqrt(.04)}
                for eps in sorted({r["eps"] for r in records})]
    inputs = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (records_path, gate_path, gate_dir/"manifest.json", metrics_path)}
    return {"schema": "latent_jepa_gate_specificity_redteam/v1", "inputs": inputs,
            "registered_gate_pass": registered["pass"], "recomputed_registered_criteria": recomputed,
            "counts": {"prompts": len({r["prompt"] for r in records}), "prefixes": len(prefixes),
                       "prefix_eps_conditions": len(groups), "records": len(records)},
            "headroom_feasibility": headroom,
            "baseline_rate_bounds": [{"prompt": key[0], "role": key[1], "t": key[2], **b}
                                     for key, b in sorted(bounds.items())],
            "stratified": stratified, "ranking_sensitivity": rank_sensitivity,
            "saved_calibration": calibration,
            "geometry": geometry, "exact_gradient_counterexample": gaussian_region_proxy(),
            "limits": ["Post-hoc saved-record audit; registered gate remains failed and no pathwise RL is authorized by it.",
                       "Measured baseline feasibility bounds are not population-probability bounds; subsets based on deltas are descriptive, not unbiased confirmatory tests.",
                       "base_reach is an independent selection draw, not the measured r0 used in intervention deltas.",
                       "Wrong-answer identities, selection-mode/fallback flag, measured wrong baseline, wrong-target critic changes, gradient norms, token flips and branch RNG draws were not saved.",
                       "The Gaussian-mean KL is a geometric comparison only: an intervention on a sampled action is not itself a change of the actor policy.",
                       "The analytic proxy proves non-necessity of a finite-radius gate for exact local gradients; it does not explain the actual learned critic's errors.",
                       "Positive ranking includes only empirically varied prefix conditions and establishes no signal on the omitted constant-outcome conditions.",
                       "Local action-gradient evidence does not establish useful actor-parameter updates or current-representation critic reliability after unfreezing."]}


def render(result):
    head = result["headroom_feasibility"]
    lines = ["# Critic specificity: independent saved-record redteam", "",
             "The registered critic gate remains failed. The records support useful local gold-directed signal, while neither proving a reliable update estimator nor proving that the failed wrong-answer control is a pure gate-design artifact.", "",
             "## Registered arithmetic and bootstrap", "",
             "Recomputed both registered aggregate subsets from immutable records, including prompt-cluster bootstrap bounds using the original CPU RNG seed and draw counts. All means, SEs, correlation bounds and pass decisions reproduce within floating-point tolerance. Overall pass remains false.", "",
             "| Subset | Gold gain | Lower95 | Gold vs random ± SE | Gold vs wrong ± SE | Wrong own gain | Lower95 |",
             "| --- | ---: | ---: | --- | --- | ---: | ---: |"]
    for name, r in result["recomputed_registered_criteria"].items():
        lines.append(f"| {name} | {r['grad_gain']:.5f} | {r['grad_gain_lower95']:.5f} | {r['vs_random']:.5f} ± {r['vs_random_se']:.5f} | {r['vs_wrong']:.5f} ± {r['vs_wrong_se']:.5f} | {r['wrong_dir_own_gain']:.5f} | {r['wrong_dir_own_gain_lower95']:.5f} |")
    cal = result["saved_calibration"]
    lines += ["", "## Probability calibration is imperfect and distinct from gradient direction", "",
              "The frozen actor's repeated calibration reach is0.193359. Over critic updates1000→4000, mean gold probability rises0.043788→0.092996, hindsight CE falls9.246609→6.932762, correlation rises0.672428→0.761364, and debiased Brier falls0.104124→0.061684. The final mean probability remains less than half measured reach. For the20 prompts with measured reach≥0.75, final mean predicted probability is only0.469058. This is useful ranking with substantial underconfidence, not a calibrated reach model.", "",
              f"All {cal['train_logs']} saved fresh-CE training logs are finite (last {cal['final_train']['fresh_ce']:.6f}). This is no observed empty-grammar/fit-failure trigger; it cannot rule out wrong-answer control labels omitted from logs. Probability value error and local derivative error are different: an underconfident but monotone mapping can preserve derivative directions, while a perfectly calibrated aggregate can still have wrong local derivatives.", "",
              "## Saturation is real, but does not explain the whole failure", "",
              "Gold and wrong-answer events are disjoint. Each saved delta constrains its unrecorded measured baseline: 0 ≤ baseline + delta ≤ 1; their sum is ≤ 1. Intersecting those inequalities across both radii/directions gives sharp feasibility bounds without substituting the independent selection draw for the measured baseline.", "",
              "| Descriptive prefix subset | Prefixes | Wrong own gain | Positive / zero / negative conditions | Own minus random, prompt mean ± SE |",
              "| --- | ---: | ---: | --- | --- |"]
    for name, r in head.items():
        c, paired = r["positive_zero_negative"], r["own_vs_random_prompt"]
        lines.append(f"| {name} | {r['prefixes']} | {r['wrong_own_prefix_mean']:.5f} | {c['positive']} / {c['zero']} / {c['negative']} | {paired['mean']:.5f} ± {paired['se']:.5f} |")
    lines += ["", f"The deltas identify both measured baseline rates exactly at {head['both_baseline_rates_exact']['prefixes']}/207 prefixes. At least 39 prefixes have wrong reach 32/32; improving that measured rate is impossible. But 105 prefixes provably have wrong baseline below 1, and their wrong-directed own gain is still negative. These subsets are selected using observed deltas, so they are descriptive bounds, not new significance tests or replacement pass criteria.", "",
              "Wrong-direction relative preservation against random perturbations is compatible with a useful direction, but not sufficient to establish its correctness. The actual wrong answer, its baseline probability, critic probability change and gradient norm were omitted. The mode is chosen on an independent selection continuation draw in the code; that avoids selecting it on the same noise used to measure the deltas. The saved records cannot count mode-selected versus fallback cases.", "",
              "## Finite-radius interventions test more than local gradient correctness", "",
              "| eps | Action displacement norm | Coordinate noise SDs along direction | KL of hypothetical equal Gaussian mean shift | Radius / RL target0.02 mean-shift radius |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for r in result["geometry"]:
        lines.append(f"| {r['eps']:g} | {r['radius']:.3f} | {r['coordinate_noise_sd_lengths']:.1f} | {r['hypothetical_gaussian_mean_shift_kl']:.1f} | {r['ratio_to_rl_target_002_mean_shift_radius']:.1f} |")
    proxy = result["exact_gradient_counterexample"]
    lines += ["", "This KL column is a geometric reference, not the actual gate intervention's policy KL: the gate moves a realized latent, whereas the actor update changes a Gaussian mean. Still, the gate's radii are 20–40 times the nominal mean displacement associated with RL target0.02. Failure at these finite radii does not determine the infinitesimal derivative's sign.", "",
              "An exact deterministic proxy makes the distinction concrete. Let a wrong answer occur when X is in [−0.1,0.1], X ~ Normal(mu,0.05²), and let the correct answer be its complement. At mu0.01 the exact wrong-reach gradient points left. A tiny step left improves wrong reach; a norm0.2 step overshoots its mode and reduces wrong reach, while both the gold and wrong directions increase correct reach. No critic approximation error is involved:", "",
              f"- Baseline wrong reach: {proxy['baseline_wrong_reach']:.6f}; exact derivative: {proxy['wrong_gradient']:.6f}.",
              f"- Wrong-directed gain at radius0.002: {proxy['tiny_wrong_directed_gain']:+.6f}; at radius0.2: {proxy['finite_wrong_directed_gain']:+.6f}.",
              f"- Correct reach gain at radius0.2: gold direction {proxy['finite_gold_directed_gold_gain']:+.6f}, wrong direction {proxy['finite_wrong_directed_gold_gain']:+.6f}.", "",
              "This proves the gate is not a necessary condition for an exact local gradient in general. It does not prove overshoot caused the actual gate failure. Do not reinterpret the original gate as passed.", "",
              "## Ranking and directional evidence", "",
              "The registered correlation globally ranks all values, then centers ranks within each prefix/radius; this differs from ranking separately inside each prefix. Removing oracle and mean directions does not erase the observed association:", "",
              "| Subset / directions | Registered-style rho | Lower95 | Separate within-prefix rho | Lower95 | Varied prefix/radius conditions |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for subset, scopes in result["ranking_sensitivity"].items():
        for scope, pair in scopes.items():
            a, b = pair["registered_rank_definition"], pair["actual_within_prefix_ranks"]
            lines.append(f"| {subset} / {scope} | {a['rho']:.4f} | {a['lower95']:.4f} | {b['rho']:.4f} | {b['lower95']:.4f} | {a['varied_prefix_eps']} |")
    lines += ["", "Correct-directed critic probability change is nonnegative at every recorded radius (204 positive and 3 zero prefixes at each radius), but correct reach changes are positive at only21/207 and29/207 prefixes, negative at5/207 and8/207, and otherwise zero. Larger critic probability is not itself proof of improved decoded reach. Quantized 32-continuation outcomes and hard decoder boundaries limit this comparison; records cannot distinguish a true zero effect from sampling resolution or failed gradient calibration.", "",
              "## Ranked next steps, not launched", "",
              "1. Before another fit, add missing diagnostic observability and deterministic semantic tests: wrong target identity and mode/fallback source, independent selection and measured baseline counts, exact continuation coupling, own-target predicted change, gradient norm and decoder flips. Preserve the failed gate. Existing records cannot recover those fields.",
              "2. At the same frozen actor and critic, a narrow action diagnostic should compare paired signed interventions at a predeclared smaller radius relevant to the actual actor trust-region displacement, with the current radii as a reference. Test central finite differences, own-target headroom and predictor probability changes using independent selection and common-noise outcome evaluation. This separates overshoot/mode saturation from wrong derivatives. It is evaluation, not more actor or SFT training; it needs a new registered protocol, not a post-hoc pass condition.",
              "3. If action gradients survive that diagnostic, test their projection through actor parameters at a fixed KL against the critic-free score gradient on the same heldout decision states. A strong action direction can be annihilated or reversed by shared-parameter interference. Use no learned V baseline. Predeclare the information needed before authorizing an actor training experiment.",
              "4. Only then design one critic-heavy no-V actor experiment, with frozen interfaces initially so the critic's state/action coordinates and decoder remain fixed; use current-policy critic targets and explicit actor-versus-critic data/update accounting. Unfreezing introduces representation and decoder-policy drift and requires additional diagnostics/full policy constraints. It is not justified by the inconclusive one-pass SFT comparison.", "",
              "These are ranked experimental designs, not launched workloads or measured outcomes. No new training, neural evaluation, checkpoint changes, or gate relaxation occurred in this redteam.", "",
              "## Limits", "", *[f"- {x}" for x in result["limits"]], "",
              "## Inputs", "", *[f"- `{k}`: `{v}`" for k, v in result["inputs"].items()], ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit("analysis output must be fresh")
    result = analyze(args.gate_dir)
    args.out_dir.mkdir(parents=True)
    (args.out_dir/"analysis.json").write_text(json.dumps(result, indent=2)+"\n")
    (args.out_dir/"report.md").write_text(render(result))
    print(json.dumps({"registered_gate_pass": result["registered_gate_pass"], "output": str(args.out_dir)}))


if __name__ == "__main__":
    main()
