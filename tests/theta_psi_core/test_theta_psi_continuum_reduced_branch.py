import json
from pathlib import Path

from theta_psi_continuum_reduced_branch import analyze_reduction, derive_working_branch


def _data():
    return json.loads((Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "рабочая_ветвь_условия.json").read_text(encoding="utf-8"))


def test_working_branch_has_expected_primary_and_secondary_constraints():
    result = derive_working_branch(_data()["continuum_candidate"])
    assert result["closure_verified"] is True
    assert len(result["primary_constraints"]) == 2
    assert len(result["secondary_constraints"]) == 2


def test_working_branch_reports_standard_smeared_algebra():
    result = derive_working_branch(_data()["continuum_candidate"])
    algebra = result["equations"]["smeared_algebra"]
    assert "{D[xi],D[eta]}" in algebra
    assert "{H[N],H[M]}" in algebra


def test_velocity_metric_does_not_pass_as_working_branch():
    candidate = dict(_data()["continuum_candidate"])
    candidate["metric_depends_on_field_velocities"] = True
    assert derive_working_branch(candidate)["closure_verified"] is False


def test_reduced_physical_pairs_are_regular():
    result = analyze_reduction(_data()["reduction_card"])
    assert result["reduction_is_regular"] is True
    assert result["all_reduced_nondegenerate"] is True


def test_reduction_keeps_two_physical_pairs():
    result = analyze_reduction(_data()["reduction_card"])
    assert [item["physical_basis_dimension"] for item in result["sectors"]] == [2, 2]
