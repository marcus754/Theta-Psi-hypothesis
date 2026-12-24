import json
from pathlib import Path

from theta_psi_bridge_from_action import derive_bridge_coefficients


def _actions():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "карточки_bridge_операторов.json")
    return json.loads(path.read_text(encoding="utf-8"))["actions"]


def test_current_minimal_action_does_not_fake_bridge_coefficients():
    result = derive_bridge_coefficients(_actions()["current_minimal_action"])
    assert result["beta_5"] is None
    assert result["beta_pol"] is None
    assert result["status"] == "bridge_not_derived"


def test_explicit_mass_coupling_derives_beta5():
    result = derive_bridge_coefficients(_actions()["mass_coupled_action"])
    assert result["beta_5"] == 0.2
    assert result["beta_5_status"] == "derived_from_action_mass_coupling"
    assert result["beta_pol"] is None


def test_explicit_polarization_operator_derives_beta_pol():
    result = derive_bridge_coefficients(_actions()["polarization_coupled_action"])
    assert result["beta_pol"] == 0.1
    assert result["beta_pol_status"] == "derived_from_action_kinetic_ratio"

