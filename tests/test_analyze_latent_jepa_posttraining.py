import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "analyze_saved_posttraining", Path(__file__).parents[1] / "scripts/analyze_latent_jepa_posttraining.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def rows(values):
    return analysis.keyed([
        {"module": f"task_{i // 2}", "question": f"q_{i}", "target": "a", "reward": value}
        for i, value in enumerate(values)
    ])


def test_pairing_uses_prompt_identity_not_row_order():
    left = rows([1, 0, 1, 0])
    right = dict(reversed(list(rows([0, 1, 0, 0]).items())))
    result = analysis.paired(left, right, draws=1000)
    assert result["difference"] == 0.25
    assert result["left_only_correct"] == 2
    assert result["right_only_correct"] == 1
    assert result["tied"] == 1


def test_identical_outcomes_have_zero_paired_uncertainty():
    panel = rows([1, 0, 1, 0])
    result = analysis.paired(panel, panel, draws=1000)
    assert result["stratified_prompt_ci95"] == [0, 0]
    assert result["hierarchical_task_prompt_ci95"] == [0, 0]


def test_missing_and_duplicate_prompts_fail_closed():
    left = rows([1, 0, 1, 0])
    right = rows([1, 0])
    with pytest.raises(ValueError, match="different prompt keys"):
        analysis.paired(left, right)
    sample = next(iter(left.values()))
    with pytest.raises(ValueError, match="duplicate prompt key"):
        analysis.keyed([sample, sample])
