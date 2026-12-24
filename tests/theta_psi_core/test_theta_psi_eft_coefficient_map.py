import json
from pathlib import Path

from theta_psi_eft_coefficient_map import generate_report, map_coefficients
from theta_psi_observables import CONTRACT


def test_map_derives_general_relativity_like_coefficients():
    result = map_coefficients({"c_Tt": 1.0, "c_Tx": 1.0, "c_S": 1.0, "c_mix": 0.0})
    assert result["mapped_coefficients"]["A_T"] == 1.0
    assert result["observables"]["gw_speed_difference"]["value"] == 0.0
    assert result["observables"]["ppn_gamma_minus_one"]["value"] == 0.0
    assert result["observables"]["extra_polarizations"]["value"] == 0
    assert result["kinetic_status"] == "regular_signs"


def test_map_exposes_speed_violation_from_coefficients():
    result = map_coefficients({"c_Tt": 1.0, "c_Tx": 0.7, "c_S": 1.0, "c_mix": 0.0})
    assert result["observables"]["gw_speed_difference"]["value"] < -0.1


def test_missing_coefficient_is_not_replaced_by_zero():
    result = map_coefficients({"c_Tt": 1.0, "c_Tx": None, "c_S": 1.0, "c_mix": None})
    assert result["observables"]["gw_speed_difference"]["value"] is None
    assert result["observables"]["ppn_gamma_minus_one"]["value"] is None


def test_report_uses_observational_contract():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "коэффициентные_ветви.json")
    report = generate_report(json.loads(path.read_text(encoding="utf-8")))
    assert report["status"].startswith("coefficient-to-observable")
    assert report["branches"][0]["comparison"]["overall_status"] == "passes_current_contract"
    assert report["branches"][1]["comparison"]["overall_status"] == "excluded"
    assert CONTRACT["gw_speed_difference"]["interval"]
