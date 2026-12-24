import json
from pathlib import Path

from theta_psi_parameter_uncertainty import infer_with_uncertainty


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "наблюдения_с_ошибками.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_complete_observations_get_local_errors():
    result = infer_with_uncertainty(_candidates()["complete_synthetic_data"])
    assert result["locally_identifiable"] is True
    assert result["one_sigma_parameter_errors"] is not None
    assert result["status"] == "uncertainty_estimated"


def test_missing_observation_keeps_uncertainty_underdetermined():
    result = infer_with_uncertainty(_candidates()["incomplete_data"])
    assert result["locally_identifiable"] is False
    assert result["status"] == "uncertainty_underdetermined"


def test_weighted_fit_reports_chi_square():
    result = infer_with_uncertainty(_candidates()["complete_synthetic_data"])
    assert result["weighted_chi_square"] >= 0
    assert result["degrees_of_freedom"] >= 0
