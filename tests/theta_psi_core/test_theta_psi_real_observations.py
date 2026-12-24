import json
from pathlib import Path

from theta_psi_real_observations import build_report


def _data():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "реальные_наблюдения.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_real_catalog_has_sources_for_all_entries():
    report = build_report(_data())
    assert report["status"] == "real_external_constraints_catalogued"
    assert all(entry["source"] for entry in report["observations"])


def test_real_data_are_not_claimed_as_direct_defect_measurements():
    report = build_report(_data())
    assert report["direct_theta_psi_parameter_constraints"] == []
    assert "c4" in report["underdetermined_theta_psi_parameters"]


def test_catalog_contains_hbar_gw_and_ppn_entries():
    names = {entry["name"] for entry in build_report(_data())["observations"]}
    assert {"hbar_CODATA", "gw_speed_difference_GW170817", "ppn_gamma_Cassini"}.issubset(names)
