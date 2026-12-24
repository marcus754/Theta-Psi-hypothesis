import json
from pathlib import Path

from theta_psi_dirac_from_dynamics import derive_constraints


def _cards():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "динамические_карточки_связей.json")
    return json.loads(path.read_text(encoding="utf-8"))["sectors"]


def test_singular_hessian_generates_primary_constraint():
    result = derive_constraints(_cards()["second_class_pair"])
    assert result["velocity_hessian_nullity"] == 1
    assert len(result["primary_constraints"]) == 1


def test_consistency_generates_secondary_constraint():
    result = derive_constraints(_cards()["second_class_pair"])
    assert len(result["secondary_constraints"]) == 1
    assert result["all_constraint_rank"] == 2
    assert result["all_constraint_bracket_rank"] == 2


def test_first_class_constraint_gets_diagnostic_gauge_row():
    result = derive_constraints(_cards()["first_class_pair"])
    assert result["first_class_constraint_count"] == 1
    assert result["gauge_pair_rank"] == 1
    assert len(result["diagnostic_gauge_conditions"]) == 1


def test_regular_sector_has_no_primary_constraints():
    result = derive_constraints(_cards()["regular_sector"])
    assert result["velocity_hessian_nullity"] == 0
    assert result["primary_constraints"] == []
    assert result["reduced_phase_dimension"] == 2

