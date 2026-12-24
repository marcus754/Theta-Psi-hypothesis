import json
from pathlib import Path

from theta_psi_mixed_minisuperspace_dirac import derive_minisuperspace


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "смешанный_minisuperspace_кандидат.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_mixed_action_has_all_canonical_momenta():
    result = derive_minisuperspace(_candidates()["healthy_mixed_branch"])
    assert set(result["canonical_momenta"]) == {"p_a", "p_R", "p_s", "p_N"}
    assert result["mixing_present"] is True


def test_lapse_generates_primary_secondary_and_gauge_constraints():
    result = derive_minisuperspace(_candidates()["healthy_mixed_branch"])
    assert result["primary_constraint"] == "p_N = 0"
    assert result["lapse_gauge_condition"] == "N - 1 = 0"
    assert result["constraint_pair_second_class"] is True


def test_kinetic_hessian_is_regular_for_positive_coefficients():
    result = derive_minisuperspace(_candidates()["healthy_mixed_branch"])
    assert all(value != 0 for value in result["numeric_kinetic_hessian_eigenvalues"])


def test_zero_polarization_kinetic_term_is_detected_as_singular():
    result = derive_minisuperspace(_candidates()["singular_polarization_branch"])
    assert 0.0 in result["numeric_kinetic_hessian_eigenvalues"]
