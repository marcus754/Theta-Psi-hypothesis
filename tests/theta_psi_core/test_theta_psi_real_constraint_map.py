import json
from pathlib import Path

from theta_psi_real_constraint_map import map_real_constraints


def _data():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "реальные_наблюдения.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_gw_bound_maps_to_tensor_speed_interval():
    report = map_real_constraints(_data())
    interval = report["eft_constraints"]["tensor_speed_squared_B_T_over_A_T"]["interval"]
    assert interval[0] < 1.0 < interval[1]
    assert report["eft_constraints"]["tensor_speed_squared_B_T_over_A_T"]["mapping_status"] == "derived_from_GW_speed_bound"


def test_cassini_maps_conditionally_to_alpha5():
    report = map_real_constraints(_data())
    interval = report["eft_constraints"]["alpha_5"]["interval"]
    assert interval[0] < interval[1]
    assert report["eft_constraints"]["alpha_5"]["mapping_status"] == "derived_conditionally_from_Cassini"


def test_defect_parameters_remain_unconstrained():
    report = map_real_constraints(_data())
    assert "c4" in report["not_constrained_directly"]
    assert "c_star" in report["not_constrained_directly"]

