"""Pure saved-outcome checks; no model import or execution."""
import copy
import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "reconstruct_initial", Path(__file__).parents[1] / "scripts/reconstruct_latent_jepa_initial.py"
)
reconstruct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reconstruct)


def panel():
    rows = [{"module": f"task_{i // 32}", "question": f"question_{i}", "target": "a",
             "reward": float(i < 109)} for i in range(576)]
    initial = {"kind": "bench_dev", "step": 0, "free_mean/accuracy": 109 / 576}
    for task in range(18):
        initial[f"free_mean_module/task_{task}"] = sum(r["reward"] for r in rows[task * 32:(task + 1) * 32]) / 32
    return rows, [initial]


def verify(rows, metrics, final):
    return reconstruct.verify_reconstruction(rows, metrics, [final], prefix="free_mean", expected=109 / 576)


def test_exact_metrics_and_reordered_final_keys_are_accepted():
    rows, metrics = panel()
    assert verify(rows, metrics, list(reversed(rows))) == 109 / 576


def test_same_overall_score_with_changed_task_scores_is_rejected():
    rows, metrics = panel()
    changed = copy.deepcopy(rows)
    changed[0]["reward"], changed[-1]["reward"] = 0.0, 1.0
    with pytest.raises(ValueError, match="module accuracy"):
        verify(changed, metrics, rows)


def test_same_score_and_size_with_a_different_prompt_is_rejected():
    rows, metrics = panel()
    final = copy.deepcopy(rows)
    final[0]["question"] = "another question"
    with pytest.raises(ValueError, match="prompt keys"):
        verify(rows, metrics, final)


def test_initial_accuracy_difference_fails():
    rows, metrics = panel()
    rows[0]["reward"] = 0.0
    with pytest.raises(ValueError, match="accuracy did not reproduce"):
        verify(rows, metrics, rows)
