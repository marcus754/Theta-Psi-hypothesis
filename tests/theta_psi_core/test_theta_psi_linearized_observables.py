import json
from pathlib import Path

from theta_psi_linearized_observables import derive_observables, generate_report
from theta_psi_observables import CONTRACT


def _branch_report():
    path = Path(__file__).parents[2] / "results" / "theta_psi_core" / "рабочие_ветви_отчёт.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_linearized_coefficients_derive_light_speed():
    result = derive_observables({"linearized_coefficients": {"A_T": 2, "B_T": 2, "alpha_5": 0, "extra_polarizations": 0}})
    assert result["gw_speed_difference"]["value"] == 0.0
    assert result["ppn_gamma_minus_one"]["value"] == 0.0
    assert result["fifth_force_strength"]["value"] == 0.0


def test_unknown_coefficients_remain_unknown():
    result = derive_observables({"linearized_coefficients": {"A_T": None, "B_T": None, "alpha_5": None}})
    assert result["gw_speed_difference"]["value"] is None
    assert result["ppn_gamma_minus_one"]["value"] is None


def test_negative_tensor_kinetic_coefficient_is_not_accepted():
    result = derive_observables({"linearized_coefficients": {"A_T": -1, "B_T": 1}})
    assert result["gw_speed_difference"]["value"] is None


def test_report_can_exclude_a_branch_from_derived_speed():
    report = generate_report(_branch_report(), CONTRACT)
    assert report["status"] == "linearized effective-observable screening"
    assert report["branches"][1]["comparison"]["overall_status"] == "excluded"
    assert report["branches"][2]["comparison"]["overall_status"] == "underdetermined"
