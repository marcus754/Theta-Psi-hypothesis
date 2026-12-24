import json
from pathlib import Path

from theta_psi_extended_action_symbolic import derive_extended_action


def _actions():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "расширенное_действие_карточки.json")
    return json.loads(path.read_text(encoding="utf-8"))["actions"]


def test_symbolic_mass_coupling_derives_beta5():
    result = derive_extended_action(_actions()["healthy_extension"])
    assert result["numeric"]["beta_5"] == 0.2
    assert result["numeric"]["beta_pol"] == 0.1


def test_radial_vacuum_is_stationary_and_has_positive_mass():
    result = derive_extended_action(_actions()["healthy_extension"])
    assert result["radial_vacuum_stationary"] is True
    assert result["numeric"]["radial_mass_squared"] > 0


def test_kinetic_hessian_signs_are_checked():
    result = derive_extended_action(_actions()["healthy_extension"])
    assert result["ghost_free_kinetic_signs"] is True
    result_bad = derive_extended_action(_actions()["ghost_extension"])
    assert result_bad["ghost_free_kinetic_signs"] is False


def test_full_status_is_not_claimed_for_bad_extension():
    result = derive_extended_action(_actions()["ghost_extension"])
    assert result["status"] == "extended_sector_failed_checks"
