import json
from pathlib import Path

from theta_psi_minisuperspace_reduction import derive_reduction


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "смешанный_minisuperspace_кандидат.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_physical_basis_is_derived_after_constraint_pairs_are_removed():
    result = derive_reduction(_candidates()["healthy_mixed_branch"])
    assert result["regularity_verified"] is True
    assert result["physical_coordinates_derived"] == ["R", "p_R", "s", "p_s"]


def test_lapse_and_clock_pairs_are_second_class_locally():
    result = derive_reduction(_candidates()["healthy_mixed_branch"])
    assert result["lapse_pair_bracket"] != 0
    assert result["clock_pair_bracket_at_candidate"] != 0


def test_reduced_form_has_full_rank():
    result = derive_reduction(_candidates()["healthy_mixed_branch"])
    assert result["reduced_form_rank"] == 4


def test_singular_kinetic_branch_is_rejected():
    result = derive_reduction(_candidates()["singular_polarization_branch"])
    assert result["regularity_verified"] is False


def test_mixing_enters_hamiltonian_constraint():
    result = derive_reduction(_candidates()["healthy_mixed_branch"])
    assert "R*g*s" in result["hamiltonian_constraint"]
