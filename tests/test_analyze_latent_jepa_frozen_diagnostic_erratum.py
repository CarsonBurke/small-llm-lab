"""Disclosed numeric-validator erratum only; no outcome-effect calculation."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = load("strict_frozen_diagnostic_test_fixtures", Path(__file__).with_name(
    "test_analyze_latent_jepa_frozen_diagnostic.py"))
erratum = load("frozen_diagnostic_validation_erratum", ROOT / "scripts" /
               "analyze_latent_jepa_frozen_diagnostic_erratum.py")


def prepared_fixture(tmp_path):
    path = tmp_path / "run"
    protocol, _, records = fixtures.fixture_run(path)
    snapshot = tmp_path / "predeclared_snapshot"
    (snapshot / "scripts").mkdir(parents=True)
    original = ROOT / "scripts" / "analyze_latent_jepa_frozen_diagnostic.py"
    shutil.copy2(original, snapshot / "scripts" / original.name)
    fixtures.write_json(snapshot / "snapshot.json", {"sha256": {str(Path("scripts") / original.name):
                                                                erratum.ORIGINAL_ANALYZER_SHA256}})
    protocol["source_snapshot"] = {"path": str(snapshot),
                                   "manifest_sha256": erratum.sha256_file(snapshot / "snapshot.json")}
    protocol["gradient"] = {"parity": {"step_projection_absolute_error_max": 1e-5}}
    protocol["radii"][0] = protocol["primary_radius"] = 0.005
    for record in records:
        if record["radius"] == 0.01:
            record["radius"] = record["actual_step_norm"] = 0.005
            record["actual_signed_projection"] = record["sign"] * 0.005
    fixtures.write_json(path / "protocol.json", protocol)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest.update(protocol=protocol, protocol_sha256=erratum.sha256_file(path / "protocol.json"))
    fixtures.write_json(path / "manifest.json", manifest)
    fixtures.write_jsonl(path / "records.jsonl", records)
    fixtures.reseal(path, "protocol.json", "manifest.json", "records.jsonl")
    return path, records


def realistic_small_step_record(records):
    return next(record for record in records if record["family"] == "mean"
                and record["direction"] == "gold" and record["radius"] == 0.005 and record["sign"] == 1)


def test_realistic_roundoff_is_rejected_by_original_but_within_predeclared_bound(tmp_path):
    path, records = prepared_fixture(tmp_path)
    record = realistic_small_step_record(records)
    record.update(actual_step_norm=0.004999894010976554,
                  actual_signed_projection=0.004999893979219105,
                  requested_step_error=2.615e-7, orthogonal_step_error=2.615e-7)
    fixtures.write_jsonl(path / "records.jsonl", records)
    fixtures.reseal(path, "records.jsonl")
    with pytest.raises(ValueError, match="actual intervention norm"):
        fixtures.analysis.audit(path)
    erratum.audit(path)
    receipt = erratum.validation_erratum_receipt(path)
    assert receipt["not_pristine_preregistered_implementation_pass"] is True
    assert receipt["preregistered_audit_passed"] is False
    assert receipt["no_outcome_effects_calculated_by_this_receipt"] is True
    assert len(receipt["disagreeing_metadata_rows"]) == 1
    assert receipt["disagreeing_metadata_rows"][0]["strict_norm_guard_pass"] is False
    assert receipt["disagreeing_metadata_rows"][0]["strict_projection_guard_pass"] is False
    assert receipt["predeclared_signed_step_absolute_bound"] == 1e-5
    assert receipt["maximum_observed_requested_vector_error"] == 2.615e-7


@pytest.mark.parametrize("field,value,match", [
    ("actual_step_norm", 0.005 + 1.01e-5, "intervention norm"),
    ("actual_signed_projection", 0.005 + 1.01e-5, "intervention sign"),
    ("requested_step_error", 1.01e-5, "requested signed step"),
    ("orthogonal_step_error", 1.01e-5, "requested signed step"),
])
def test_errors_beyond_the_predeclared_bound_still_fail(tmp_path, field, value, match):
    path, records = prepared_fixture(tmp_path)
    realistic_small_step_record(records)[field] = value
    fixtures.write_jsonl(path / "records.jsonl", records)
    fixtures.reseal(path, "records.jsonl")
    with pytest.raises(ValueError, match=match):
        erratum.audit(path)


def test_erratum_does_not_silently_apply_when_original_audit_passes(tmp_path):
    path, _ = prepared_fixture(tmp_path)
    fixtures.analysis.audit(path)
    with pytest.raises(ValueError, match="erratum is not applicable"):
        erratum.validation_erratum_receipt(path)


def test_all_original_statistical_and_rendering_functions_are_ast_identical():
    original = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(
        (ROOT / "scripts" / "analyze_latent_jepa_frozen_diagnostic.py").read_text()).body
        if isinstance(node, ast.FunctionDef)}
    corrected = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(
        (ROOT / "scripts" / "analyze_latent_jepa_frozen_diagnostic_erratum.py").read_text()).body
        if isinstance(node, ast.FunctionDef)}
    assert all(original[name] == corrected[name] for name in set(original) - {"audit", "main"})


def test_original_analyzer_hash_authority_cannot_be_replaced_with_erratum_hash(tmp_path):
    path, _ = prepared_fixture(tmp_path)
    protocol = json.loads((path / "protocol.json").read_text())
    protocol["analyzer_sha256"] = erratum.sha256_file(ROOT / "scripts" /
                                                     "analyze_latent_jepa_frozen_diagnostic_erratum.py")
    fixtures.write_json(path / "protocol.json", protocol)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest.update(protocol=protocol, protocol_sha256=erratum.sha256_file(path / "protocol.json"))
    fixtures.write_json(path / "manifest.json", manifest)
    fixtures.reseal(path, "protocol.json", "manifest.json")
    with pytest.raises(ValueError, match="original analyzer source"):
        erratum.audit(path)
