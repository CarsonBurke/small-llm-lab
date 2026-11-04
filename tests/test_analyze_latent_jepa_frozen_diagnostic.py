"""Saved-metadata and scalar-analysis tests; no neural model imports."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_latent_jepa_frozen_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("frozen_diagnostic_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture_run(path, *, abstain=False):
    path.mkdir()
    (path / "source").mkdir()
    (path / "source" / "evaluation.py").write_text("# immutable fixture; no model execution\n")
    gate = path.parent / f"{path.name}_original_gate.json"
    write_json(gate, {"pass": False})
    protocol = {
        "radii": [0.01, 0.2], "primary_radius": 0.01, "families": list(analysis.FAMILIES),
        "directions": list(analysis.DIRECTIONS), "measurement_continuations": 4,
        "selection_continuations": 4, "direction_samples": 4, "max_batch_rows": 64,
        "panel_prompts": 2,
        "analysis": {"bootstrap_draws": 100, "bootstrap_seed": 0},
        "analyzer_sha256": analysis.sha256_file(SCRIPT),
        "pretrain_sha256": "pretrained-parent", "critic_sha256": "failed-critic-parent",
        "original_gate": {"path": str(gate), "sha256": analysis.sha256_file(gate)},
    }
    write_json(path / "protocol.json", protocol)
    grammar = [[False] * 258 for _ in range(33)]
    for slot in range(32):
        for symbol in range(257):
            grammar[slot][symbol] = True
    grammar[0][256] = False  # retain the historical nonempty grammar
    grammar[0][257] = True
    grammar[-1][256] = True
    write_json(path / "grammar.json", {"allowed": grammar})
    mask = np.where(np.asarray(grammar), 0.0, float("-inf")).astype(np.float32)
    manifest = {"schema": "fixture", "protocol": protocol,
                "protocol_sha256": analysis.sha256_file(path / "protocol.json"),
                "parents": {"pretrain": "pretrained-parent", "critic": "failed-critic-parent"},
                "sources": {"evaluation.py": analysis.sha256_file(path / "source" / "evaluation.py")},
                "actual_grammar_sha256": hashlib.sha256(b"torch.float32:(33, 258):" + mask.tobytes()).hexdigest()}
    write_json(path / "manifest.json", manifest)
    prefixes, records = [], []
    for prompt in range(2):
        for role in (["first", "later"] if prompt == 0 else ["first"]):
            identity = f"p{prompt:03d}_{role}_t{0 if role == 'first' else 1}"
            wrong = None if abstain and prompt == 1 else "wrong"
            bank = f"{identity}.bank"
            (path / bank).write_bytes(f"persisted state and independent banks for {identity}".encode())
            available = [d for d in analysis.DIRECTIONS if d != "wrong" or wrong is not None]
            prefix = {"prefix_id": identity, "prompt": prompt, "role": role,
                      "t": 0 if role == "first" else 1, "gold": "correct", "wrong": wrong,
                      "question": f"question {prompt}", "recoverable": True,
                      "gold_codec_symbols": analysis.encoded_named_bytes("correct"),
                      "wrong_codec_symbols": analysis.encoded_named_bytes(wrong) if wrong is not None else None,
                      "wrong_selection": {"source": "own" if wrong is not None else "abstain"},
                      "measurement_bank_sha256": f"M_{identity}",
                      "selection_bank_sha256": f"S_{identity}", "direction_bank_sha256": f"D_{identity}",
                      "bank_path": bank, "bank_sha256": analysis.sha256_file(path / bank),
                      "directions": {family: {d: {"vector": [1.0, 0.0], "norm": 1.0} for d in available}
                                     for family in analysis.FAMILIES}}
            for family in analysis.FAMILIES:
                prefix[f"selection_{family}_gold"] = [0, 0, 0, 0]
                prefix[f"selection_{family}_wrong"] = [1, 0, 1, 0] if wrong is not None else None
            prefixes.append(prefix)
            for family in analysis.FAMILIES:
                conditions = [("baseline", 0.0, 0)] + [
                    (direction, radius, sign) for direction in available
                    for radius in protocol["radii"] for sign in (-1, 1)]
                for direction, radius, sign in conditions:
                    reward = [0, 0, 0, 0]
                    own = [0, 0, 0, 0] if wrong is not None else None
                    if direction == "gold" and sign == 1:
                        reward = [1, 0, 0, 0]
                    if direction == "wrong" and sign == 1:
                        own = [0, 1, 0, 0]
                    records.append({"prefix_id": identity, "prompt": prompt, "role": role, "t": prefix["t"],
                                    "family": family, "direction": direction, "radius": radius, "sign": sign,
                                    "actual_step_norm": radius, "zero_direction": False,
                                    "actual_signed_projection": sign * radius,
                                    "orthogonal_step_error": 0.0, "requested_step_error": 0.0,
                                    "outcomes_gold": reward, "outcomes_wrong": own,
                                    "answers": ["correct" if reward[i] else "wrong" if own and own[i] else None
                                                for i in range(4)],
                                    "current_tokens": [3] * 4, "critic_gold": [0.2] * 4,
                                    "critic_wrong": [0.1] * 4 if wrong is not None else None,
                                    "measurement_bank_sha256": prefix["measurement_bank_sha256"]})
    write_jsonl(path / "prefixes.jsonl", prefixes)
    write_jsonl(path / "records.jsonl", records)
    write_jsonl(path / "panel_base.jsonl", [
        {"prompt": prompt, "id": hashlib.sha256(f"question {prompt}".encode()).hexdigest(),
         "question": f"question {prompt}", "gold": "correct", "module": "fixture_module",
         "base_tokens": [3, 4, 5], "base_valid": [True, True, True],
         "role_positions": {"first": 0, "later": 1 if prompt == 0 else -1}}
        for prompt in range(2)])
    (path / "base_bank.pt").write_bytes(b"full base state bank fixture; no model execution")
    coupling = {"checks": 0, "maximum_critic_logp_difference": 0.0,
                "binary_and_token_and_answer_equality": True}
    write_json(path / "coupling_checks.json", coupling)
    parity = {
        "max_log_probability_error": 0.0, "max_probability_error": 0.0, "max_gradient_error": 0.0,
        "gradient_goals": [{"full_norm": 1.0, "cached_norm": 1.0, "relative_error": 0.0,
                            "cosine": 1.0, "tiny": False}] * 2}
    write_json(path / "critic_cache_parity.json", {**parity, "by_role": {"first": parity, "later": parity}})
    completion = {"status": "complete", "optimizer_updates": 0, "prefix_count": len(prefixes),
                  "record_count": len(records),
                  "model_before": {"actor": "actor-state", "critic": "critic-state", "decoder": "decoder-state"},
                  "model_after": {"actor": "actor-state", "critic": "critic-state", "decoder": "decoder-state"}}
    completion["coupling_checks"] = coupling
    artifacts = ["manifest.json", "protocol.json", "prefixes.jsonl", "records.jsonl", "grammar.json",
                 "coupling_checks.json", "critic_cache_parity.json", "panel_base.jsonl", "base_bank.pt"] + [p["bank_path"] for p in prefixes]
    completion["artifacts"] = {name: analysis.sha256_file(path / name) for name in artifacts}
    write_json(path / "completion.json", completion)
    return protocol, prefixes, records


def reseal(path, *names):
    completion = json.loads((path / "completion.json").read_text())
    for name in names:
        completion["artifacts"][name] = analysis.sha256_file(path / name)
    write_json(path / "completion.json", completion)


def test_complete_predeclared_bank_is_audited_and_retains_pairing(tmp_path):
    path = tmp_path / "run"
    fixture_run(path)
    result = analysis.analyze(path)
    assert result["original_gate_pass"] is False
    assert result["audits"]["optimizer_updates"] == 0
    assert len(result["primary_effects"]) == 2
    for effect in result["primary_effects"]:
        assert effect["central_plus_minus"]["mean"] == 0.25
        assert effect["central_plus_minus"]["prompt_cluster_ci95"] == [0.25, 0.25]
        assert effect["central_plus_minus"]["positive_paired_continuations"] == 3


def test_wrong_abstentions_are_not_zero_improvement_samples(tmp_path):
    path = tmp_path / "run"
    fixture_run(path, abstain=True)
    result = analysis.analyze(path)
    assert result["selection_sources"] == {"own": 2, "abstain": 1}
    own = next(e for e in result["primary_effects"] if e["event"] == "wrong")
    assert own["central_plus_minus"]["prefixes"] == 2
    assert own["central_plus_minus"]["mean"] == 0.25
    gold = next(e for e in result["primary_effects"] if e["event"] == "gold")
    assert gold["central_plus_minus"]["prefixes"] == 3


@pytest.mark.parametrize("change,match", [
    ("protocol", "protocol SHA"), ("source", "source snapshot"),
    ("weights", "model states changed"), ("training", "optimizer updates"),
    ("bank", "artifact hash"), ("incomplete", "incomplete"),
])
def test_immutable_input_and_completion_corruption_is_rejected(tmp_path, change, match):
    path = tmp_path / "run"
    fixture_run(path)
    if change == "protocol":
        protocol = json.loads((path / "protocol.json").read_text())
        protocol["primary_radius"] = 0.2
        write_json(path / "protocol.json", protocol)
    elif change == "source":
        (path / "source" / "evaluation.py").write_text("changed source")
    elif change == "bank":
        bank = analysis.jsonl(path / "prefixes.jsonl")[0]["bank_path"]
        (path / bank).write_bytes(b"changed noise")
    elif change == "incomplete":
        (path / "completion.json").unlink()
    else:
        completion = json.loads((path / "completion.json").read_text())
        if change == "weights":
            completion["model_after"]["actor"] = "different"
        else:
            completion["optimizer_updates"] = 1
        write_json(path / "completion.json", completion)
    with pytest.raises(ValueError, match=match):
        analysis.audit(path)


@pytest.mark.parametrize("change,match", [
    ("duplicate", "duplicate condition"), ("missing", "condition grid"),
    ("noise", "different measurement noise"), ("invalid_target", "outcome labels"),
    ("count", "outcome count"), ("norm", "intervention norm"),
    ("label", "outcome labels"), ("sign", "intervention sign"),
])
def test_condition_integrity_is_rejected_even_with_resealed_file_hash(tmp_path, change, match):
    path = tmp_path / "run"
    _, _, records = fixture_run(path)
    if change == "duplicate":
        records.append(copy.deepcopy(records[-1]))
    elif change == "missing":
        records.pop()
    elif change == "noise":
        records[-1]["measurement_bank_sha256"] = "a different paired bank"
    elif change == "invalid_target":
        records[-1]["outcomes_gold"] = records[-1]["outcomes_wrong"] = [1] * 4
    elif change == "count":
        records[-1]["outcomes_gold"] = [0] * 3
    elif change == "norm":
        records[-1]["actual_step_norm"] = 10.0
    elif change == "label":
        records[-1]["answers"] = ["correct"] * 4
    elif change == "sign":
        records[-1]["actual_signed_projection"] *= -1
    write_jsonl(path / "records.jsonl", records)
    completion = json.loads((path / "completion.json").read_text())
    completion["record_count"] = len(records)
    write_json(path / "completion.json", completion)
    reseal(path, "records.jsonl")
    with pytest.raises(ValueError, match=match):
        analysis.audit(path)


def test_bootstrap_averages_prefixes_within_prompt_then_equal_prompt_weight():
    result = analysis.paired_summary([np.ones(4), np.ones(4), -np.ones(4)], [0, 0, 1], draws=100)
    assert result["mean"] == 0
    assert result["prefixes"] == 3 and result["prompts"] == 2
    assert result["conditional_measurement_mc_se"] == 0
    assert result["positive_paired_continuations"] == 8
    assert result["negative_paired_continuations"] == 4


def test_headroom_selection_never_reads_measured_outcomes(tmp_path):
    path = tmp_path / "run"
    _, prefixes, _ = fixture_run(path)
    prefix = prefixes[0]
    assert analysis.selection_stratum(prefix, "mean", "wrong", "independent_wrong_headroom")
    prefix["selection_mean_wrong"] = [1] * 4
    assert not analysis.selection_stratum(prefix, "mean", "wrong", "independent_wrong_headroom")
    assert analysis.selection_stratum(prefix, "mean", "gold", "independent_unreached_recoverable")
    prefix["selection_mean_gold"] = [0, 0, 1, 0]
    assert not analysis.selection_stratum(prefix, "mean", "gold", "independent_unreached_recoverable")


def test_structurally_irrecoverable_gold_cannot_have_observed_success(tmp_path):
    path = tmp_path / "run"
    _, prefixes, _ = fixture_run(path)
    prefixes[0]["recoverable"] = False
    write_jsonl(path / "prefixes.jsonl", prefixes)
    reseal(path, "prefixes.jsonl")
    with pytest.raises(ValueError, match="structurally irrecoverable"):
        analysis.audit(path)


def test_loaded_grammar_corruption_is_rejected_even_with_resealed_json(tmp_path):
    path = tmp_path / "run"
    fixture_run(path)
    grammar = json.loads((path / "grammar.json").read_text())
    grammar["allowed"][0][256] = True
    write_json(path / "grammar.json", grammar)
    reseal(path, "grammar.json")
    with pytest.raises(ValueError, match="loaded critic grammar"):
        analysis.audit(path)


def test_codec_alias_and_cross_prefix_noise_reuse_are_rejected(tmp_path):
    for change, match in (("codec", "codec symbols"), ("noise", "reuse a noise bank")):
        path = tmp_path / change
        _, prefixes, _ = fixture_run(path)
        if change == "codec":
            prefixes[0]["wrong_codec_symbols"] = [257] + [-1] * 32
        else:
            prefixes[1]["measurement_bank_sha256"] = prefixes[0]["measurement_bank_sha256"]
        write_jsonl(path / "prefixes.jsonl", prefixes)
        reseal(path, "prefixes.jsonl")
        with pytest.raises(ValueError, match=match):
            analysis.audit(path)


def test_chunking_parity_failure_is_not_an_analysis_outcome(tmp_path):
    path = tmp_path / "run"
    fixture_run(path)
    coupling = json.loads((path / "coupling_checks.json").read_text())
    coupling["binary_and_token_and_answer_equality"] = False
    write_json(path / "coupling_checks.json", coupling)
    completion = json.loads((path / "completion.json").read_text())
    completion["coupling_checks"] = coupling
    write_json(path / "completion.json", completion)
    reseal(path, "coupling_checks.json")
    with pytest.raises(ValueError, match="not invariant"):
        analysis.audit(path)


def test_filtering_a_prefix_cannot_be_hidden_by_completion_counts(tmp_path):
    path = tmp_path / "run"
    _, prefixes, records = fixture_run(path)
    removed = prefixes.pop()["prefix_id"]
    records = [row for row in records if row["prefix_id"] != removed]
    write_jsonl(path / "prefixes.jsonl", prefixes)
    write_jsonl(path / "records.jsonl", records)
    completion = json.loads((path / "completion.json").read_text())
    completion.update(prefix_count=len(prefixes), record_count=len(records))
    write_json(path / "completion.json", completion)
    reseal(path, "prefixes.jsonl", "records.jsonl")
    with pytest.raises(ValueError, match="eligible prefix cohort"):
        analysis.audit(path)


def test_incomplete_evaluation_never_creates_analysis(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        analysis.main([str(tmp_path / "absent")])
    assert not (tmp_path / "absent" / "analysis").exists()
