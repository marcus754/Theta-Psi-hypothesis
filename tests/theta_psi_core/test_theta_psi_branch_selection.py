import json
from pathlib import Path

from theta_psi_branch_selection import classify_branch


def _branches():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "рабочие_ветви_ядра.json")
    return json.loads(path.read_text(encoding="utf-8"))["branches"]


def test_field_only_metric_is_working_branch():
    result = classify_branch(_branches()["field_only_metric"])
    assert result["status"] == "working_safe_branch"
    assert result["continue_in_parameter_reconstruction"] is True


def test_degenerate_velocity_branch_remains_conditional():
    result = classify_branch(_branches()["degenerate_velocity_metric"])
    assert result["status"] == "conditional_degenerate_alternative"
    assert result["continue_in_parameter_reconstruction"] is False


def test_nondegenerate_velocity_branch_is_not_selected():
    result = classify_branch(_branches()["nondegenerate_velocity_metric"])
    assert result["status"] == "rejected_or_unfinished"
