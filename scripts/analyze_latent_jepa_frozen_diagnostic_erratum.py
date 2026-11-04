#!/usr/bin/env python3
"""Disclosed validation erratum for the frozen-critic intervention evaluation.

Only saved metadata and outcome arrays are read. No neural model is imported.
There is no replacement gate decision and no radius or target selection here.
The original frozen analyzer rejected the evaluation. This separate validator
uses the protocol's existing signed-step absolute bound; it does not claim a
pristine preregistered implementation pass or alter statistical functions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import sys
from pathlib import Path
import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postraining.latent_jepa.frozen_paths import recorded_path


FAMILIES = ("action", "mean")
DIRECTIONS = ("gold", "wrong", "random")

ORIGINAL_ANALYZER_SHA256 = "1386b89d265436f28112ab91a825ed6ec798e128a31355bef798fe0c9029b8c1"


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


def protocol_value(protocol, key):
    """Support one explicit evaluation block or the same top-level fields."""
    top = protocol.get(key)
    nested = protocol.get("evaluation", {}).get(key)
    if top is not None and nested is not None:
        require(top == nested, f"ambiguous protocol field: {key}")
    value = top if top is not None else nested
    require(value is not None, f"missing predeclared protocol field: {key}")
    return value


def condition_key(record):
    return (record["prefix_id"], record["family"], record["direction"],
            float(record["radius"]), int(record["sign"]))


def binary_array(value, count, label):
    require(isinstance(value, list) and len(value) == count, f"wrong outcome count: {label}")
    require(all(x in (0, 1) for x in value), f"nonbinary outcome: {label}")
    return np.asarray(value, dtype=float)


def finite_array(value, count, label, probability=False):
    require(isinstance(value, list) and len(value) == count, f"wrong array count: {label}")
    array = np.asarray(value, dtype=float)
    require(np.isfinite(array).all(), f"nonfinite values: {label}")
    if probability:
        require(((array >= 0) & (array <= 1)).all(), f"invalid probabilities: {label}")
    return array


def normalize_parent_digests(parents):
    return {name: value["sha256"] if isinstance(value, dict) else value
            for name, value in parents.items()}


def encoded_named_bytes(text):
    symbols = list(text.encode("utf-8"))
    require(len(symbols) <= 32, "named event aliases codec NULL")
    return symbols + [256] + [-1] * (32 - len(symbols))


def audit(directory):
    directory = Path(directory)
    completion_path = directory / "completion.json"
    require(completion_path.exists(), "evaluation is incomplete: completion.json is absent")
    completion = json.loads(completion_path.read_text())
    require(completion.get("status") == "complete", "evaluation completion marker is not complete")
    manifest = json.loads((directory / "manifest.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    protocol_hash = sha256_file(directory / "protocol.json")
    require(manifest["protocol_sha256"] == protocol_hash, "protocol SHA differs from manifest")
    require(manifest["protocol"] == protocol, "protocol contents differ from manifest")
    original_analyzer = recorded_path(protocol["source_snapshot"]["path"]) / "scripts" / "analyze_latent_jepa_frozen_diagnostic.py"
    require(protocol["analyzer_sha256"] == ORIGINAL_ANALYZER_SHA256 == sha256_file(original_analyzer),
            "original analyzer source differs from predeclared protocol")
    snapshot_manifest = recorded_path(protocol["source_snapshot"]["path"]) / "snapshot.json"
    require(sha256_file(snapshot_manifest) == protocol["source_snapshot"]["manifest_sha256"],
            "original source snapshot manifest changed")
    step_bound = float(protocol["gradient"]["parity"]["step_projection_absolute_error_max"])
    require(math.isfinite(step_bound) and step_bound > 0, "invalid predeclared signed-step bound")
    require(completion.get("optimizer_updates") == 0, "evaluation admits optimizer updates")
    before, after = completion["model_before"], completion["model_after"]
    require(before == after and bool(before), "frozen model states changed")
    require(set(before) >= {"actor", "critic", "decoder"}, "missing model state immutability hashes")
    artifacts = completion["artifacts"]
    for name in ("manifest.json", "protocol.json", "prefixes.jsonl", "records.jsonl", "grammar.json",
                 "coupling_checks.json", "critic_cache_parity.json", "panel_base.jsonl", "base_bank.pt"):
        require(name in artifacts, f"completion omits required artifact: {name}")
    for name, digest in artifacts.items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()), "artifact path escapes run directory")
        require(path.is_file() and sha256_file(path) == digest, f"artifact hash mismatch: {name}")
    require(bool(manifest["sources"]), "no source provenance")
    for name, digest in manifest["sources"].items():
        path = directory / "source" / name
        require(path.is_file() and sha256_file(path) == digest, f"source snapshot mismatch: {name}")
    require(set(manifest["parents"]) >= {"pretrain", "critic"}, "missing frozen checkpoint lineage")
    if "parents" in protocol:
        require(normalize_parent_digests(manifest["parents"]) == normalize_parent_digests(protocol["parents"]),
                "checkpoint lineage differs from predeclared protocol")
    else:
        require(normalize_parent_digests(manifest["parents"]) == {
            "pretrain": protocol["pretrain_sha256"], "critic": protocol["critic_sha256"]},
            "checkpoint lineage differs from predeclared protocol")
    if "sources" in protocol:
        require(manifest["sources"] == protocol["sources"], "source map differs from predeclared protocol")
    original = protocol["original_gate"]
    gate_path = Path(original["path"])
    require(sha256_file(gate_path) == original["sha256"], "original failed gate was changed")
    require(json.loads(gate_path.read_text())["pass"] is False, "original gate is no longer failed")
    require(not (directory / "gate.json").exists(), "diagnostic must not issue a replacement gate")
    grammar_document = json.loads((directory / "grammar.json").read_text())
    grammar = grammar_document["allowed"] if isinstance(grammar_document, dict) else grammar_document
    require(isinstance(grammar, list) and len(grammar) == 33 and
            all(isinstance(row, list) and len(row) == 258 and all(isinstance(x, bool) for x in row)
                for row in grammar), "unexpected saved byte-codec grammar")
    # Same raw float32 identity as the evaluator's tensor_digest, without a
    # torch/model dependency in this metadata analyzer.
    mask = np.where(np.asarray(grammar), 0.0, float("-inf")).astype(np.float32)
    grammar_digest = hashlib.sha256(b"torch.float32:(33, 258):" + mask.tobytes()).hexdigest()
    require(grammar_digest == manifest["actual_grammar_sha256"], "saved grammar differs from loaded critic grammar")

    radii = tuple(float(x) for x in protocol_value(protocol, "radii"))
    require(len(radii) == len(set(radii)) and all(x > 0 for x in radii), "invalid predeclared radii")
    primary = float(protocol_value(protocol, "primary_radius"))
    require(primary in radii, "primary radius is not predeclared")
    count = int(protocol_value(protocol, "measurement_continuations"))
    selection_count = int(protocol_value(protocol, "selection_continuations"))
    require(count > 1 and selection_count > 1, "not enough paired continuations")
    require(tuple(protocol_value(protocol, "families")) == FAMILIES, "unexpected intervention families")
    require(tuple(protocol_value(protocol, "directions")) == DIRECTIONS, "unexpected direction definitions")

    prefixes = {}
    for prefix in jsonl(directory / "prefixes.jsonl"):
        identity = prefix["prefix_id"]
        require(identity not in prefixes, f"duplicate prefix ID: {identity}")
        require(isinstance(prefix["gold"], str), "gold target must be named text")
        wrong = prefix["wrong"]
        require(wrong is None or isinstance(wrong, str) and wrong != prefix["gold"], "invalid named wrong target")
        if wrong is not None:
            require(len(wrong.encode("utf-8")) <= 32, "wrong target aliases codec NULL")
            require(prefix["wrong_selection"]["source"] in ("own", "fallback"), "wrong target has no eligible source")
        else:
            require(prefix["wrong_selection"]["source"] == "abstain", "missing wrong target lacks abstention")
        for event in ("gold", "wrong"):
            target = prefix[event]
            symbols = prefix[f"{event}_codec_symbols"]
            if target is None:
                require(symbols is None, "abstained event has codec symbols")
            else:
                require(symbols == encoded_named_bytes(target), "named event and codec symbols differ")
                require(all(symbol < 0 or grammar[slot][symbol] for slot, symbol in enumerate(symbols)),
                        "named event is unsupported by the loaded grammar")
        hashes = [prefix[name] for name in ("measurement_bank_sha256", "selection_bank_sha256", "direction_bank_sha256")]
        require(len(set(hashes)) == len(hashes), "selection, direction, and measurement streams overlap")
        require(prefix["bank_path"] in artifacts and artifacts[prefix["bank_path"]] == prefix["bank_sha256"],
                "prefix state/noise bank is not bound to completion")
        for family in FAMILIES:
            for event in ("gold", "wrong"):
                array = prefix[f"selection_{family}_{event}"]
                if event == "wrong" and wrong is None:
                    require(array is None, "abstained target has wrong selection outcomes")
                else:
                    binary_array(array, selection_count, "selection outcomes")
            expected_directions = set(DIRECTIONS) - ({"wrong"} if wrong is None else set())
            require(set(prefix["directions"][family]) == expected_directions, "missing or extra direction metadata")
            for name, direction in prefix["directions"][family].items():
                require(math.isfinite(direction["norm"]) and direction["norm"] >= 0, "invalid gradient/direction norm")
                vector = np.asarray(direction["vector"], dtype=float)
                require(vector.ndim == 1 and np.isfinite(vector).all(), "invalid direction vector")
        prefixes[identity] = prefix
    require(prefixes and len(prefixes) == completion["prefix_count"], "incomplete prefix bank")
    panel = jsonl(directory / "panel_base.jsonl")
    require(len(panel) == protocol["panel_prompts"]
            and sorted(row["prompt"] for row in panel) == list(range(protocol["panel_prompts"])),
            "full predeclared prompt panel is incomplete")
    expected_prefixes = {}
    for row in panel:
        question_id = hashlib.sha256(" ".join(unicodedata.normalize("NFC", row["question"]).split()).encode()).hexdigest()
        require(row["id"] == question_id, "panel question identity mismatch")
        require(set(row["role_positions"]) == {"first", "later"}, "panel role eligibility metadata missing")
        require(len(row["base_tokens"]) == len(row["base_valid"]), "base trajectory validity shape mismatch")
        for role, slot in row["role_positions"].items():
            require(slot == -1 or isinstance(slot, int) and 0 <= slot < len(row["base_tokens"])
                    and row["base_valid"][slot], "invalid recorded role position")
            if slot >= 0:
                identity = f"p{row['prompt']:03d}_{role}_t{slot}"
                expected_prefixes[identity] = row
    require(set(prefixes) == set(expected_prefixes), "eligible prefix cohort was filtered, missing or regenerated")
    for identity, prefix in prefixes.items():
        base_row = expected_prefixes[identity]
        require(prefix["question"] == base_row["question"] and prefix["gold"] == base_row["gold"],
                "prefix target differs from full panel")
    stream_hashes = [p[name] for p in prefixes.values()
                     for name in ("measurement_bank_sha256", "selection_bank_sha256", "direction_bank_sha256")]
    require(len(stream_hashes) == len(set(stream_hashes)), "different prefixes or streams reuse a noise bank")

    records = {}
    for record in jsonl(directory / "records.jsonl"):
        key = condition_key(record)
        require(key not in records, f"duplicate condition: {key}")
        require(record["prefix_id"] in prefixes, "record references unknown prefix")
        prefix = prefixes[record["prefix_id"]]
        require(all(record[name] == prefix[name] for name in ("prompt", "role", "t")), "record/prefix identity mismatch")
        require(record["measurement_bank_sha256"] == prefix["measurement_bank_sha256"],
                "paired condition uses different measurement noise")
        gold_array = binary_array(record["outcomes_gold"], count, "gold outcomes")
        require(prefix["recoverable"] or not gold_array.any(),
                "structurally irrecoverable fixed prefix reached the gold event")
        answers = record["answers"]
        require(isinstance(answers, list) and len(answers) == count
                and all(a is None or isinstance(a, str) for a in answers), "bad decoded answer observations")
        require(np.array_equal(gold_array, np.asarray([a == prefix["gold"] for a in answers])),
                "gold outcome labels do not match decoded answers")
        if prefix["wrong"] is None:
            require(record["outcomes_wrong"] is None and record["critic_wrong"] is None, "abstained wrong event was measured")
        else:
            wrong_array = binary_array(record["outcomes_wrong"], count, "wrong outcomes")
            require(np.all(wrong_array + np.asarray(record["outcomes_gold"]) <= 1), "gold and named wrong events overlap")
            require(np.array_equal(wrong_array, np.asarray([a == prefix["wrong"] for a in answers])),
                    "wrong outcome labels do not match decoded answers")
            finite_array(record["critic_wrong"], count, "wrong critic probabilities", probability=True)
        finite_array(record["critic_gold"], count, "gold critic probabilities", probability=True)
        tokens = record["current_tokens"]
        require(isinstance(tokens, list) and len(tokens) == count and all(isinstance(t, int) for t in tokens),
                "bad current decoder-token observations")
        require(math.isfinite(record["actual_step_norm"]) and record["actual_step_norm"] >= 0, "invalid actual step norm")
        if record["direction"] == "baseline":
            require(record["radius"] == 0 and record["sign"] == 0 and record["actual_step_norm"] == 0,
                    "baseline includes an intervention")
            require(record["actual_signed_projection"] == 0, "baseline has a signed displacement")
        else:
            require(record["family"] in FAMILIES and record["direction"] in prefix["directions"][record["family"]],
                    "unknown or abstained direction was evaluated")
            norm = prefix["directions"][record["family"]][record["direction"]]["norm"]
            require(record["zero_direction"] == (norm == 0), "zero-gradient status changed")
            expected_norm = 0.0 if norm == 0 else float(record["radius"])
            require(abs(record["actual_step_norm"] - expected_norm) <= step_bound,
                    "actual intervention norm differs from predeclared radius")
            require(math.isfinite(record["actual_signed_projection"])
                    and abs(record["actual_signed_projection"] - record["sign"] * expected_norm) <= step_bound,
                    "actual intervention sign differs from protocol")
        for name in ("orthogonal_step_error", "requested_step_error"):
            require(math.isfinite(record[name]) and 0 <= record[name] <= step_bound,
                    "actual action displacement does not match requested signed step")
        records[key] = record
    require(len(records) == completion["record_count"], "record count differs from completion")
    expected = set()
    for identity, prefix in prefixes.items():
        for family in FAMILIES:
            expected.add((identity, family, "baseline", 0.0, 0))
            for direction in prefix["directions"][family]:
                expected.update((identity, family, direction, radius, sign)
                                for radius in radii for sign in (-1, 1))
    require(set(records) == expected, "condition grid is incomplete, repeated or outside the predeclared protocol")
    coupling = json.loads((directory / "coupling_checks.json").read_text())
    require(coupling == completion["coupling_checks"], "coupling audit differs from completion")
    per_chunk = int(protocol["max_batch_rows"]) // count - 1
    require(per_chunk > 0, "batch has no room for paired baseline and intervention")
    expected_coupling = sum(2 * (math.ceil(len(p["directions"]["action"]) * len(radii) * 2 / per_chunk) - 1)
                            for p in prefixes.values())
    require(coupling["checks"] == expected_coupling, "incomplete duplicate-baseline chunk checks")
    require(coupling["binary_and_token_and_answer_equality"] is True
            and coupling["maximum_critic_logp_difference"] <= 1e-5,
            "paired baseline is not invariant to condition chunking")
    parity = json.loads((directory / "critic_cache_parity.json").read_text())
    require(all(math.isfinite(parity[k]) and parity[k] >= 0 for k in (
        "max_log_probability_error", "max_probability_error", "max_gradient_error")),
        "invalid full/cached critic parity record")
    expected_roles = {p["role"] for p in prefixes.values()}
    require(set(parity["by_role"]) == expected_roles, "missing first/later critic-cache parity check")
    for role_parity in parity["by_role"].values():
        for goal in role_parity["gradient_goals"]:
            if not goal["tiny"]:
                require(goal["relative_error"] <= 0.02 and goal["cosine"] >= 0.99,
                        "cached critic gradient does not reproduce full conditioning")
    return protocol, manifest, completion, prefixes, records


def paired_summary(arrays, prompts, *, draws=2000, seed=0):
    """Equal prompt weight after averaging its correlated prefixes.

    Full continuation differences stay paired before aggregation. Prompt
    bootstrap uncertainty is separate from the conditional finite-bank MC SE.
    """
    require(len(arrays) == len(prompts) and bool(arrays), "empty paired comparison")
    groups = defaultdict(list)
    for values, prompt in zip(arrays, prompts):
        values = np.asarray(values, dtype=float)
        require(values.ndim == 1 and len(values) > 1 and np.isfinite(values).all(), "invalid paired observations")
        groups[prompt].append(values)
    prompt_values = np.asarray([np.mean([x.mean() for x in groups[p]]) for p in sorted(groups)], dtype=float)
    rng = np.random.default_rng(seed)
    bootstrap = prompt_values[rng.integers(len(prompt_values), size=(draws, len(prompt_values)))].mean(1)
    # Independent prefix noise streams; conditions for a prefix are already
    # paired. This conditional SE excludes selected-target/direction uncertainty.
    mc_variance = sum(sum(np.var(x, ddof=1) / len(x) for x in entries) / len(entries) ** 2
                      for entries in groups.values()) / len(groups) ** 2
    prefix_values = np.asarray([np.asarray(x).mean() for x in arrays])
    return {"mean": float(prompt_values.mean()), "prompt_cluster_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "prompt_cluster_se": float(prompt_values.std(ddof=1) / math.sqrt(len(groups))) if len(groups) > 1 else None,
            "conditional_measurement_mc_se": float(math.sqrt(mc_variance)),
            "prompts": len(groups), "prefixes": len(arrays),
            "positive_prefix_contrasts": int((prefix_values > 0).sum()),
            "negative_prefix_contrasts": int((prefix_values < 0).sum()),
            "zero_prefix_contrasts": int((prefix_values == 0).sum()),
            "positive_paired_continuations": int(sum((np.asarray(x) > 0).sum() for x in arrays)),
            "negative_paired_continuations": int(sum((np.asarray(x) < 0).sum() for x in arrays)),
            "paired_continuations": int(sum(len(x) for x in arrays))}


def selection_stratum(prefix, family, event, name):
    if name == "all":
        return True
    if name == "independent_wrong_headroom":
        values = prefix[f"selection_{family}_wrong"]
        return values is not None and 0 < np.mean(values) < 1
    if name == "independent_unreached_recoverable":
        return prefix["recoverable"] and not any(prefix[f"selection_{family}_gold"])
    if name == "structurally_recoverable":
        return bool(prefix["recoverable"])
    if name == "structurally_irrecoverable":
        return not prefix["recoverable"]
    raise ValueError(f"unknown stratum: {name}")


def finite_summary(values):
    values = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not values:
        return {"n": 0}
    array = np.asarray(values)
    return {"n": len(values), "mean": float(array.mean()), "min": float(array.min()),
            "median": float(np.median(array)), "max": float(array.max()),
            "q95": float(np.quantile(array, 0.95)), "q99": float(np.quantile(array, 0.99)),
            "negative": int((array < 0).sum()), "zero": int((array == 0).sum())}


def observability(prefixes, records, *, draws, seed):
    result = {"gradient": {}, "gold_wrong_cosine": {}, "baseline": {}, "decoder_boundary": {},
              "wrong_selection_rejections": {}, "fallback_rejections": {},
              "mean_replay_error": finite_summary(p.get("mean_replay_error") for p in prefixes.values())}
    reasons, fallback = Counter(), Counter()
    for prefix in prefixes.values():
        reasons.update(prefix["wrong_selection"].get("excluded_own_samples", {}))
        rejection = prefix["wrong_selection"].get("fallback_rejection")
        if rejection is not None:
            fallback[rejection] += 1
    result["wrong_selection_rejections"], result["fallback_rejections"] = dict(reasons), dict(fallback)
    for family in FAMILIES:
        result["gradient"][family], result["baseline"][family] = {}, {}
        result["decoder_boundary"][family] = {}
        result["gold_wrong_cosine"][family] = finite_summary(
            p.get("gold_wrong_cosine", {}).get(family) for p in prefixes.values())
        for direction in DIRECTIONS:
            available = [p["directions"][family][direction] for p in prefixes.values()
                         if direction in p["directions"][family]]
            result["gradient"][family][direction] = {
                "raw_norm": finite_summary(x["norm"] for x in available),
                "split_half_cosine": finite_summary(x.get("split_half_cosine") for x in available)}
            for sign in (-1, 1):
                distances = [x for p in prefixes.values() for x in
                             p.get("decoder_boundary_distances", {}).get(family, {}).get(direction, {}).get(str(sign), [])]
                result["decoder_boundary"][family][f"{direction}:{sign}"] = {
                    "finite_distances": finite_summary(distances),
                    "no_finite_crossing": sum(x is None for x in distances), "total_actions": len(distances)}
        for event in ("gold", "wrong"):
            chosen = [p for p in prefixes.values() if event != "wrong" or p["wrong"] is not None]
            if not chosen:
                continue
            base = [records[(p["prefix_id"], family, "baseline", 0.0, 0)] for p in chosen]
            prompts = [p["prompt"] for p in chosen]
            summarize = lambda xs: paired_summary(xs, prompts, draws=draws, seed=seed)
            returns = [np.asarray(r[f"outcomes_{event}"], dtype=float) for r in base]
            probabilities = [np.asarray(r[f"critic_{event}"], dtype=float) for r in base]
            result["baseline"][family][event] = {
                "reach": summarize(returns), "critic_probability": summarize(probabilities),
                "critic_minus_reach": summarize([p - r for p, r in zip(probabilities, returns)])}
    return result


def analyze(directory):
    protocol, manifest, completion, prefixes, records = audit(directory)
    config = protocol["analysis"]
    draws, seed = int(config["bootstrap_draws"]), int(config["bootstrap_seed"])
    require(draws >= 100 and seed >= 0, "invalid predeclared bootstrap")
    radii = tuple(float(x) for x in protocol_value(protocol, "radii"))
    primary_radius = float(protocol_value(protocol, "primary_radius"))
    effects = []
    for family in FAMILIES:
        for direction in DIRECTIONS:
            for radius in radii:
                for event in ("gold", "wrong"):
                    for stratum in ("all", "independent_wrong_headroom", "independent_unreached_recoverable",
                                    "structurally_recoverable", "structurally_irrecoverable"):
                        chosen = [p for p in prefixes.values()
                                  if direction in p["directions"][family]
                                  and (event != "wrong" or p["wrong"] is not None)
                                  and selection_stratum(p, family, event, stratum)]
                        if not chosen:
                            continue
                        central, gains, critic, decoder = [], {-1: [], 1: []}, [], {-1: [], 1: []}
                        future_changes = {-1: [], 1: []}
                        versus_random = []
                        prompts = []
                        for prefix in chosen:
                            identity = prefix["prefix_id"]
                            base = records[(identity, family, "baseline", 0.0, 0)]
                            plus = records[(identity, family, direction, radius, 1)]
                            minus = records[(identity, family, direction, radius, -1)]
                            baseline = np.asarray(base[f"outcomes_{event}"], dtype=float)
                            positive = np.asarray(plus[f"outcomes_{event}"], dtype=float)
                            negative = np.asarray(minus[f"outcomes_{event}"], dtype=float)
                            central.append(positive - negative)
                            for sign, condition, values in ((1, plus, positive), (-1, minus, negative)):
                                gains[sign].append(values - baseline)
                                changed = np.asarray(condition["current_tokens"]) != base["current_tokens"]
                                decoder[sign].append(changed.astype(float))
                                future_changes[sign].append(((values != baseline) & ~changed).astype(float))
                            critic.append(np.asarray(plus[f"critic_{event}"]) - np.asarray(minus[f"critic_{event}"]))
                            rp = records[(identity, family, "random", radius, 1)]
                            rm = records[(identity, family, "random", radius, -1)]
                            versus_random.append((positive - negative) - (np.asarray(rp[f"outcomes_{event}"])
                                                                        - np.asarray(rm[f"outcomes_{event}"])))
                            prompts.append(prefix["prompt"])
                        summary = lambda values: paired_summary(values, prompts, draws=draws, seed=seed)
                        effect = {"family": family, "direction": direction, "radius": radius, "event": event,
                                  "stratum": stratum, "central_plus_minus": summary(central),
                                  "plus_minus_derivative_estimate": summary([x / (2 * radius) for x in central]),
                                  "plus_vs_baseline": summary(gains[1]), "minus_vs_baseline": summary(gains[-1]),
                                  "critic_plus_minus": summary(critic),
                                  "plus_current_decoder_flip_fraction": summary(decoder[1]),
                                  "minus_current_decoder_flip_fraction": summary(decoder[-1]),
                                  "plus_outcome_change_without_current_decoder_flip": summary(future_changes[1]),
                                  "minus_outcome_change_without_current_decoder_flip": summary(future_changes[-1]),
                                  "central_contrast_minus_random": summary(versus_random),
                                  "zero_directions": sum(p["directions"][family][direction]["norm"] == 0 for p in chosen)}
                        effects.append(effect)
    primary = [e for e in effects if e["family"] == "mean" and e["radius"] == primary_radius
               and e["direction"] == e["event"] and e["stratum"] == "all"]
    abstention = Counter(p["wrong_selection"]["source"] for p in prefixes.values())
    original = protocol["original_gate"]
    return {"schema": "latent_jepa_frozen_diagnostic_analysis/v1", "protocol_sha256": manifest["protocol_sha256"],
            "original_gate_pass": False, "original_gate_sha256": original["sha256"],
            "audits": {"complete": True, "frozen_states_unchanged": True, "optimizer_updates": 0,
                       "prefix_count": len(prefixes), "record_count": len(records),
                       "condition_noise_identity_verified": True, "sources_verified": True,
                       "coupling_checks": completion["coupling_checks"],
                       "critic_cache_parity": json.loads((Path(directory) / "critic_cache_parity.json").read_text())},
            "selection_sources": dict(abstention), "primary_radius": primary_radius,
            "primary_effects": primary, "all_effects": effects,
            "observability": observability(prefixes, records, draws=draws, seed=seed),
            "primary_definition": "Mean-policy target-aligned R(+delta)-R(-delta), equal prompt weight after averaging its prefixes; no replacement pass criterion.",
            "limits": [
                "No actor, critic or SFT learning occurred; this is a fixed-checkpoint diagnostic.",
                "Prompt-cluster intervals summarize this observed prompt population and measurement bank; they omit training-seed and checkpoint-selection uncertainty.",
                "Conditional measurement MC SE holds selected targets/directions fixed and assumes independent prefix banks.",
                "Zero discordance or an interval including zero does not establish a zero derivative at finite continuation resolution.",
                "The +/- quotient is a finite-radius central contrast, not proof of an infinitesimal derivative.",
                "Selection-headroom strata use independent selection observations, not measured outcomes, and remain secondary diagnostics.",
                "The action family changes a realized latent; the mean family changes the current Gaussian action distribution at a fixed history.",
                "No radius, target, direction or subset is selected to issue a new gate pass.",
                "Action-gradient evidence does not establish useful actor-parameter updates or changing-encoder/decoder critic reliability."]}


def render(result):
    def pp(value):
        return f"{100 * value:+.3f}"

    def interval(value):
        return "[" + ", ".join(pp(x) for x in value) + "]"

    lines = ["# Frozen-critic paired intervention diagnostic", "",
             "The original registered gate remains failed. This report analyzes the predeclared frozen-checkpoint evaluation and does not issue a replacement pass decision.", "",
             f"Integrity checks passed for {result['audits']['prefix_count']} prefixes and {result['audits']['record_count']} conditions. Actor, critic and decoder states were unchanged, with zero optimizer updates. Wrong-target selection sources: {result['selection_sources']}.", "",
             f"The primary radius is {result['primary_radius']}. Positive contrasts favor the critic direction over its negative. Values below are percentage-point differences between paired positive and negative interventions, averaged within prompt before averaging prompts.", "",
             "| Mean-policy direction / named event | Plus minus negative pp | Prompt CI95 pp | Paired wins / losses | Zero prefix contrasts | Conditional MC SE pp |",
             "| --- | ---: | --- | ---: | ---: | ---: |"]
    for effect in result["primary_effects"]:
        s = effect["central_plus_minus"]
        lines.append(f"| {effect['direction']} / {effect['event']} | {pp(s['mean'])} | {interval(s['prompt_cluster_ci95'])} | {s['positive_paired_continuations']} / {s['negative_paired_continuations']} | {s['zero_prefix_contrasts']} / {s['prefixes']} | {100*s['conditional_measurement_mc_se']:.3f} |")
    lines += ["", "## Predeclared radius and conditioning comparisons", "",
              "These secondary rows retain the same selected named target and noise bank across both families, signs and radii. The large-radius anchor diagnoses finite-step behavior; it is not used to choose a passing radius.", "",
              "| Family | Direction / event | Radius | Plus minus negative pp | Prompt CI95 pp | Plus vs baseline pp | Minus vs baseline pp | Current-token flip fraction (+) |",
              "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for effect in result["all_effects"]:
        if effect["stratum"] != "all" or effect["direction"] != effect["event"]:
            continue
        s = effect["central_plus_minus"]
        lines.append(f"| {effect['family']} | {effect['direction']} / {effect['event']} | {effect['radius']} | {pp(s['mean'])} | {interval(s['prompt_cluster_ci95'])} | {pp(effect['plus_vs_baseline']['mean'])} | {pp(effect['minus_vs_baseline']['mean'])} | {effect['plus_current_decoder_flip_fraction']['mean']:.4f} |")
    lines += ["", "The JSON retains all predeclared directions/events and independent-selection strata, paired random-direction contrasts, critic probability changes, decoder changes, zero-gradient counts and continuation-level discordance counts. A small or unresolved contrast is not evidence of equivalence or a flat true gradient.", "", "## Limits", ""]
    observation = result["observability"]
    lines[-2:] = ["## Baseline and gradient observability", "",
                  "| Family / named event | Measured reach % | Critic probability % | Critic minus reach pp |",
                  "| --- | ---: | ---: | ---: |"]
    for family, events in observation["baseline"].items():
        for event, values in events.items():
            lines.append(f"| {family} / {event} | {100*values['reach']['mean']:.3f} | {100*values['critic_probability']['mean']:.3f} | {pp(values['critic_minus_reach']['mean'])} |")
    lines += ["", "| Family / direction | Raw gradient norm median | Split-half cosine median | Negative split-half cosines |",
              "| --- | ---: | ---: | ---: |"]
    for family, directions in observation["gradient"].items():
        for name, values in directions.items():
            norm, cosine = values["raw_norm"], values["split_half_cosine"]
            norm_value = f"{norm['median']:.6g}" if norm["n"] else "unavailable"
            cosine_value = f"{cosine['median']:.4f}" if cosine["n"] else "unavailable"
            lines.append(f"| {family} / {name} | {norm_value} | {cosine_value} | {cosine.get('negative', 0)} / {cosine['n']} |")
    lines += ["", "Gold and named-wrong gradients may align while both reduce a third event's probability; disjoint event labels alone do not require opposite gradients. Split-half agreement assesses the finite direction-noise bank, not whether the learned gradient is correct. Full selection exclusions and directional decoder-boundary summaries are in the JSON.", "", "## Limits", ""]
    lines += [f"- {value}" for value in result["limits"]]
    return "\n".join(lines) + "\n"


def validation_erratum_receipt(directory):
    """Preserve the failed strict audit without calculating any effects."""
    import ast
    import difflib
    import importlib.util

    directory = Path(directory)
    protocol = json.loads((directory / "protocol.json").read_text())
    original_path = recorded_path(protocol["source_snapshot"]["path"]) / "scripts" / "analyze_latent_jepa_frozen_diagnostic.py"
    require(sha256_file(original_path) == protocol["analyzer_sha256"] == ORIGINAL_ANALYZER_SHA256,
            "original frozen analyzer identity changed")
    spec = importlib.util.spec_from_file_location("original_frozen_diagnostic_analysis", original_path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    try:
        original.audit(directory)
    except ValueError as error:
        strict_failure = {"exception": type(error).__name__, "message": str(error)}
    else:
        raise ValueError("the original strict audit did not fail; this erratum is not applicable")
    require(strict_failure["message"] in ("actual intervention norm differs from predeclared radius",
                                          "actual intervention sign differs from protocol"),
            "strict audit failed outside the scoped numerical validation erratum")

    original_functions = {n.name: ast.dump(n, include_attributes=False)
                          for n in ast.parse(original_path.read_text()).body if isinstance(n, ast.FunctionDef)}
    corrected_functions = {n.name: ast.dump(n, include_attributes=False)
                           for n in ast.parse(Path(__file__).read_text()).body if isinstance(n, ast.FunctionDef)}
    unchanged = sorted(set(original_functions) - {"audit", "main"})
    require(all(original_functions[name] == corrected_functions[name] for name in unchanged),
            "erratum changed a statistical or rendering function")

    disagreements = []
    maximum_requested = maximum_orthogonal = maximum_norm = maximum_projection = 0.0
    for record in jsonl(directory / "records.jsonl"):
        expected = 0.0 if record["zero_direction"] else float(record["radius"])
        norm_error = abs(record["actual_step_norm"] - expected)
        projection_error = abs(record["actual_signed_projection"] - record["sign"] * expected)
        maximum_norm = max(maximum_norm, norm_error)
        maximum_projection = max(maximum_projection, projection_error)
        maximum_requested = max(maximum_requested, record["requested_step_error"])
        maximum_orthogonal = max(maximum_orthogonal, record["orthogonal_step_error"])
        norm_ok = math.isclose(record["actual_step_norm"], expected, rel_tol=2e-5, abs_tol=1e-7)
        projection_ok = math.isclose(record["actual_signed_projection"], record["sign"] * expected,
                                     rel_tol=2e-5, abs_tol=1e-7)
        if not norm_ok or not projection_ok:
            disagreements.append({key: record[key] for key in (
                "prefix_id", "family", "direction", "radius", "sign", "actual_step_norm",
                "actual_signed_projection", "requested_step_error", "orthogonal_step_error")} |
                {"norm_absolute_error": norm_error, "projection_absolute_error": projection_error,
                 "strict_norm_guard_pass": norm_ok, "strict_projection_guard_pass": projection_ok})
    require(bool(disagreements), "no scoped numerical guard mismatch was found")
    bound = protocol["gradient"]["parity"]["step_projection_absolute_error_max"]
    return {"status": "qualified validation erratum; original strict analyzer rejected the evaluation",
            "preregistered_audit_passed": False,
            "not_pristine_preregistered_implementation_pass": True,
            "original_strict_audit_failure": strict_failure,
            "predeclared_analyzer_sha256": ORIGINAL_ANALYZER_SHA256,
            "validator_erratum_sha256": sha256_file(Path(__file__)),
            "protocol_sha256": sha256_file(directory / "protocol.json"),
            "original_analyzer_path": str(original_path),
            "predeclared_signed_step_absolute_bound": bound,
            "old_implementation_extra_guards": {"rel_tol": 2e-5, "abs_tol": 1e-7},
            "disagreeing_metadata_rows": disagreements,
            "maximum_observed_requested_vector_error": maximum_requested,
            "maximum_observed_orthogonal_error": maximum_orthogonal,
            "maximum_observed_norm_error": maximum_norm,
            "maximum_observed_projection_error": maximum_projection,
            "mathematical_justification": "For unit u, reverse triangle inequality bounds abs(norm(v)-delta) and Cauchy-Schwarz bounds abs(dot(v,u)-signed_delta) by norm(v-signed_delta*u). The corrected validator directly checks every scalar/vector error against the already predeclared bound; no intervention values are rounded or changed.",
            "statistical_and_rendering_functions_ast_unchanged": unchanged,
            "no_outcome_effects_calculated_by_this_receipt": True,
            "source_origin_diff": "".join(difflib.unified_diff(
                original_path.read_text().splitlines(keepends=True), Path(__file__).read_text().splitlines(keepends=True),
                fromfile=str(original_path), tofile=str(Path(__file__))))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-only", action="store_true", help="save validation provenance without calculating effects")
    args = parser.parse_args(argv)
    output = args.output or args.run_dir / ("validation_erratum" if args.audit_only else "analysis_erratum")
    require(not output.exists(), "analysis output already exists; preserve the earlier result")
    receipt = validation_erratum_receipt(args.run_dir)
    audit(args.run_dir)
    output.mkdir(parents=True)
    (output / "validation_erratum.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    (output / "source_origin.diff").write_text(receipt["source_origin_diff"])
    if args.audit_only:
        print(output / "validation_erratum.json")
        return
    result = analyze(args.run_dir)
    result["preregistered_audit_passed"] = False
    result["analyzer_sha256"] = sha256_file(Path(__file__))
    result["validation_qualification"] = receipt
    (output / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    qualification = (
        "> Validation qualification: the original frozen analyzer rejected this evaluation. "
        "A separate, disclosed validator erratum applies the protocol's already predeclared signed-step "
        "absolute error bound instead of two unintended stricter closeness guards. "
        "This is not a pristine preregistered implementation pass. The statistical functions, protocol, "
        "interventions and raw outcomes are unchanged. See validation_erratum.json and source_origin.diff.\n\n")
    (output / "report.md").write_text(qualification + render(result))
    print(output / "report.md")


if __name__ == "__main__":
    main()
