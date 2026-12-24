import json
from pathlib import Path

from theta_psi_operator_constraint_map import analyze_operator_branch, build_dynamical_card


def _branches():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "операторные_ветви_связей.json")
    return json.loads(path.read_text(encoding="utf-8"))["branches"]


def test_operator_coefficients_build_hessians():
    card = build_dynamical_card(_branches()[0])
    assert card["velocity_hessian"] == [[1.0, 0.0], [0.0, 0.0]]
    assert len(card["hamiltonian_hessian"]) == 4


def test_global_clock_coefficient_generates_primary_and_gauge():
    result = analyze_operator_branch(_branches()[0])["dirac_analysis"]
    assert result["velocity_hessian_nullity"] == 1
    assert result["first_class_constraint_count"] == 1
    assert result["gauge_pair_rank"] == 1


def test_regular_clock_coefficient_removes_primary_constraint():
    result = analyze_operator_branch(_branches()[1])["dirac_analysis"]
    assert result["velocity_hessian_nullity"] == 0
    assert result["all_constraint_rank"] == 0


def test_degenerate_clock_potential_generates_secondary_constraint():
    result = analyze_operator_branch(_branches()[2])["dirac_analysis"]
    assert len(result["primary_constraints"]) == 1
    assert len(result["secondary_constraints"]) == 1
    assert result["all_constraint_bracket_rank"] == 2
