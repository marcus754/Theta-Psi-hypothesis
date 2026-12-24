import json
from pathlib import Path

from theta_psi_eft_to_defect_map import compare_to_real_constraints, map_defect_to_eft


def _candidate():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "связь_эффективной_теории_с_дефектом.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]["reference"]


def _real_data():
    return json.loads((Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "реальные_наблюдения.json").read_text(encoding="utf-8"))


def test_bridge_predicts_linear_and_defect_observables():
    predicted = map_defect_to_eft(_candidate())
    assert predicted["A_T"] == 4.0
    assert predicted["radial_mass"] == 2.0
    assert predicted["defect_size"] == 2.0


def test_real_constraints_are_applied_to_bridge_output():
    checks = compare_to_real_constraints(map_defect_to_eft(_candidate()), _real_data())
    assert "gw_speed_squared" in checks
    assert "alpha_5" in checks
    assert "scalar_polarization_fraction" in checks


def test_bridge_is_explicitly_not_derived():
    predicted = map_defect_to_eft(_candidate())
    assert predicted["gamma_minus_one"] == 0.0
