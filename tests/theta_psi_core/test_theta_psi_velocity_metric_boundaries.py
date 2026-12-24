import json
from pathlib import Path

from theta_psi_velocity_metric_boundaries import analyze_velocity_metric


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "velocity_metric_boundary_candidates.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_velocity_metric_branch_is_flagged_for_higher_derivative_analysis():
    result = analyze_velocity_metric(_candidates()["velocity_dependent_metric"])
    assert result["higher_derivative_risk"] is True
    assert result["extra_constraint_analysis_required"] is True
    assert result["status"] == "requires_higher_derivative_and_boundary_analysis"


def test_boundary_conditions_must_be_declared():
    result = analyze_velocity_metric(_candidates()["velocity_dependent_metric"])
    assert result["boundary_differentiability"] is False
    result = analyze_velocity_metric(_candidates()["regular_boundary_branch"])
    assert result["boundary_differentiability"] is True


def test_regular_branch_has_finite_velocity_hessian():
    result = analyze_velocity_metric(_candidates()["regular_boundary_branch"])
    assert result["regular_velocity_legendre_map"] is True
    assert result["status"] == "finite_velocity_conditions_satisfied"
