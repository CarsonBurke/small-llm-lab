"""Saved-artifact integrity checks; these tests never import or execute a model."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("onepass_analysis", SCRIPTS / "analyze_latent_jepa_onepass.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture_run(path, arm="latent", interface="frozen"):
    path.mkdir()
    (path / "source").mkdir()
    (path / "source" / "sft_onepass.py").write_text("# fixture source; no model execution\n")
    (path / "final.pt").write_bytes(b"saved checkpoint fixture")
    (path / "final.pt.sha256").write_text(analysis.sha256_file(path / "final.pt"))
    ids = [analysis.question_id(f"train{i}") for i in range(4)]
    dataset = {"rule": "exclude ALL dev/sealed; shuffle without replacement", "seed": 0,
               "order_sha256": analysis.digest_ids(ids), "dataset_sha256": analysis.digest_ids(sorted(ids)),
               "counts": {"selected_subset": 4, "eligible_unique_disjoint": 4, "eligible_not_selected": 0,
                          "eligible_before_dedup": 4, "eligible_input": 4, "source_train_rows": 4,
                          "excluded_ungradable": 0, "excluded_codec_bytes": 0,
                          "excluded_answer_token_budget": 0, "excluded_sequence_length": 0,
                          "excluded_heldout_overlap": 0, "duplicate_question_rows": 0,
                          "conflicting_answer_questions": 0}}
    outcomes = [{"id": analysis.question_id(f"dev{i}"), "module": f"task{i // 2}",
                 "question": f"dev{i}", "target": "answer", "answer": "answer" if i % 2 else None,
                 "reward": float(i % 2)} for i in range(4)]
    if arm == "latent":
        for row in outcomes:
            row["bottleneck_reward"] = 1.0
    sft = {"updates": 2, "max_updates": 2, "passes": 1, "minibatch_replay": 0,
           "optimizer_retries": 0, "sealed_evaluation": False,
           "selection": "fixed last update; no dev-based checkpoint selection", "batch": 2,
           "eval_every": 1, "lr": 1e-6 if arm == "latent" else 3e-5,
           "dev_ids_sha256": analysis.digest_ids([r["id"] for r in outcomes])}
    contract = {"stage": "sft_onepass", "arm": arm, "interface": interface, "dataset": dataset,
                "sft": sft, "data": {"corpus": "same"}, "model": {"arm": arm},
                "parents": {"pretrain": arm}, "sources": {"sft_onepass.py": analysis.sha256_file(
                    path / "source" / "sft_onepass.py")}}
    write_json(path / "manifest.json", {"contract": contract})
    groups = {"predictor_in", "predictor", "mu_proj"} if arm == "latent" else {"body"}
    if interface == "unfrozen":
        groups |= {"embed", "encoder", "encoder_proj", "prototypes"} if arm == "latent" else {"embed"}
    trainability = {"groups": {k: 1 for k in sorted(groups)}, "trainable_parameters": len(groups),
                    "frozen_parameters": 10}
    write_json(path / "trainability.json", trainability)
    order = [{"position": i, "id": identity, "eligible_pool_index": i,
              "module": "train", "answer_sha256": "answer"} for i, identity in enumerate(ids)]
    write_jsonl(path / "dataset_order.jsonl", order)
    journal = [{"step": step, "start": start, "end": start + 2, "count": 2,
                "optimizer_updates": 1, "backward_passes": 1, "answer_token_exposures": 6,
                "ids_sha256": analysis.digest_ids(ids[start:start + 2])}
               for step, start in ((1, 0), (2, 2))]
    write_jsonl(path / "optimizer_exposure.jsonl", journal)
    audit = {"dataset_examples": 4, "optimizer_example_exposures": 4, "unique_optimizer_examples": 4,
             "duplicate_optimizer_exposures": 0, "dataset_passes": 1, "optimizer_updates": 2,
             "answer_token_optimizer_exposures": 12, "trainability": trainability, **dataset}
    write_json(path / "exposure_audit.json", audit)
    metrics = []
    for step in range(3):
        if step:
            metrics.append({"step": step, "kind": "train", "loss": 1.0, "examples": step * 2,
                            "batch_examples": 2, "answer_targets": 6,
                            **{f"grad/{k}": 1 for k in groups}, **{f"update/{k}": 1 for k in groups}})
        bench = {"step": step, "kind": "bench_dev", "prompts": 4, "accuracy": 0.5,
                 "module/task0": 0.5, "module/task1": 0.5, "teacher_forced_answer_ce": 1.0,
                 "teacher_forced_eval_backward_passes": 0, "teacher_forced_eval_tokens": 12}
        if arm == "latent":
            bench.update(bottleneck_accuracy=1.0, bottleneck_gap=0.5)
        metrics.append(bench)
    write_jsonl(path / "metrics.jsonl", metrics)
    for step in (0, 2):
        write_jsonl(path / f"outcomes_dev_{step:04d}.jsonl", outcomes)
    return contract


def audit(path):
    return analysis.audit_run(path, expected_examples=4, expected_updates=2)


def test_complete_audit_preserves_zero_paired_change(tmp_path):
    for name, directory in analysis.RUN_NAMES.items():
        arm, interface = name.split("_")
        fixture_run(tmp_path / directory, arm, interface)
    result = analysis.analyze(tmp_path, seed=1, draws=100, expected_examples=4, expected_updates=2)
    assert all(r["audits"]["passed"] for r in result["runs"].values())
    assert all(r["difference"] == 0 for r in result["final_minus_initial"].values())
    assert result["interface_comparisons"]["latent"]["gain_unfrozen_minus_frozen"]["hierarchical_task_prompt_ci95"] == [0, 0]
    assert result["latent_bottleneck"]["latent_frozen"]["initial_gap"]["difference"] == 0.5


@pytest.mark.parametrize("mutation,match", [
    ("duplicate_id", "duplicate IDs"), ("replay", "batch replay"),
    ("answer_exposure", "answer-token exposure"), ("source", "source snapshot"),
    ("checkpoint", "checkpoint hash"), ("missing_step", "missing/repeated"),
])
def test_corrupt_artifacts_fail_closed(tmp_path, mutation, match):
    path = tmp_path / "run"
    fixture_run(path)
    if mutation == "duplicate_id":
        rows = analysis.jsonl(path / "dataset_order.jsonl")
        rows[-1]["id"] = rows[0]["id"]
        write_jsonl(path / "dataset_order.jsonl", rows)
    elif mutation in ("replay", "answer_exposure"):
        rows = analysis.jsonl(path / "optimizer_exposure.jsonl")
        rows[0]["optimizer_updates" if mutation == "replay" else "answer_token_exposures"] += 1
        write_jsonl(path / "optimizer_exposure.jsonl", rows)
    elif mutation == "source":
        (path / "source" / "sft_onepass.py").write_text("changed")
    elif mutation == "checkpoint":
        (path / "final.pt").write_bytes(b"changed")
    elif mutation == "missing_step":
        rows = analysis.jsonl(path / "metrics.jsonl")
        write_jsonl(path / "metrics.jsonl", [r for r in rows if not (r["kind"] == "train" and r["step"] == 1)])
    with pytest.raises(ValueError, match=match):
        audit(path)


def test_initial_interface_outcome_difference_is_rejected(tmp_path):
    for name, directory in analysis.RUN_NAMES.items():
        fixture_run(tmp_path / directory, *name.split("_"))
    path = tmp_path / analysis.RUN_NAMES["latent_unfrozen"]
    rows = analysis.jsonl(path / "outcomes_dev_0000.jsonl")
    # Keep rewards/metrics unchanged; differing predictions still violate
    # the requirement for identical starting policy evaluation.
    rows[0]["answer"] = "different wrong answer"
    write_jsonl(path / "outcomes_dev_0000.jsonl", rows)
    with pytest.raises(ValueError, match="initial frozen/unfrozen outcomes differ"):
        analysis.analyze(tmp_path, seed=1, draws=100, expected_examples=4, expected_updates=2)


def test_label_identity_mismatch_between_valid_runs_is_rejected(tmp_path):
    for name, directory in analysis.RUN_NAMES.items():
        fixture_run(tmp_path / directory, *name.split("_"))
    path = tmp_path / analysis.RUN_NAMES["token_frozen"]
    rows = analysis.jsonl(path / "dataset_order.jsonl")
    rows[0]["answer_sha256"] = "a different answer"
    write_jsonl(path / "dataset_order.jsonl", rows)
    with pytest.raises(ValueError, match="dataset IDs/order/labels differ"):
        analysis.analyze(tmp_path, seed=1, draws=100, expected_examples=4, expected_updates=2)


def test_learning_rate_must_match_within_interface_pair(tmp_path):
    for name, directory in analysis.RUN_NAMES.items():
        fixture_run(tmp_path / directory, *name.split("_"))
    path = tmp_path / analysis.RUN_NAMES["token_unfrozen"]
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["contract"]["sft"]["lr"] = 1e-3
    write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="frozen/unfrozen learning rates differ"):
        analysis.analyze(tmp_path, seed=1, draws=100, expected_examples=4, expected_updates=2)


def test_incomplete_runs_do_not_create_analysis_output(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        analysis.main(["--runs-root", str(tmp_path), "--bootstrap-draws", "1000"])
    assert not (tmp_path / "ljepa_onepass_analysis_20261026").exists()


def test_change_score_comparison_retains_within_prompt_pairing():
    def panel(values):
        return analysis.keyed([{"module": "task", "question": str(i), "target": "a", "reward": v}
                               for i, v in enumerate(values)])
    initial = panel([0, 1])
    frozen = panel([1, 0])
    unfrozen = panel([0, 1])
    result = analysis.compare_signed(analysis.difference_rows(unfrozen, initial),
                                     analysis.difference_rows(frozen, initial), seed=1, draws=100)
    assert result["difference"] == 0
    assert result["positive_delta_prompts"] == result["negative_delta_prompts"] == 1
    assert "left_only_correct" not in result


@pytest.mark.parametrize("change_loss", [False, True])
def test_precision_diagnostic_must_reproduce_actual_first_training_loss(tmp_path, change_loss):
    summaries, orders = {}, {}
    for interface in ("frozen", "unfrozen"):
        path = tmp_path / interface
        fixture_run(path, "latent", interface)
        summary, _, _, order, _ = audit(path)
        summaries[f"latent_{interface}"], orders[f"latent_{interface}"] = summary, order
    ids = [r["id"] for r in orders["latent_frozen"][:2]]
    controls = ("strict_fp32_eager_frozen_grad__vs__strict_fp32_eager_unfrozen_grad",
                "bf16_eager_frozen_grad__vs__bf16_eager_unfrozen_grad",
                "bf16_compiled_frozen_nograd__vs__bf16_compiled_unfrozen_nograd")
    diagnostic = {
        "arm": "latent", "pretrain_sha256": "latent", "source_sha256": "diagnostic source",
        "trainer_sha256": summaries["latent_frozen"]["contract"]["sources"]["sft_onepass.py"],
        "first_batch_prompt_ids": ids, "first_batch_ids_sha256": analysis.digest_ids(ids),
        "measurements": {f"bf16_compiled_{i}_grad": {"production_full_tensor_loss": 1.0,
                                                     "repeat_max_abs_difference": 0.0}
                         for i in ("frozen", "unfrozen")},
        "model_state_hashes_before_equals_after": {str(i): "same state" for i in range(4)},
        "comparisons": {name: {"max_absolute_logit_difference": 0.0} for name in controls},
    }
    diagnostic["comparisons"]["bf16_compiled_frozen_grad__vs__bf16_compiled_unfrozen_grad"] = {
        "different_argmax_tokens": 1, "answer_tokens": 8, "affected_prompt_ids": [1],
        "mean_teacher_forced_softmax_kl": 0.001, "rms_logit_difference": 0.1}
    if change_loss:
        diagnostic["measurements"]["bf16_compiled_unfrozen_grad"]["production_full_tensor_loss"] = 1.001
    path = tmp_path / "precision.json"
    write_json(path, diagnostic)
    if change_loss:
        with pytest.raises(ValueError, match="initial production training loss"):
            analysis.precision_diagnostic(path, summaries, orders)
    else:
        result = analysis.precision_diagnostic(path, summaries, orders)
        assert result["input_sha256"] == analysis.sha256_file(path)
        assert result["first_production_losses"] == {"frozen": 1.0, "unfrozen": 1.0}
