import json
from pathlib import Path

from theta_psi_parameter_inference import infer_parameters


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "обратные_наблюдения_параметров.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_all_five_positive_observables_identify_parameters():
    result = infer_parameters(_candidates()["complete_observations"])
    assert result["optimizer_success"] is True
    assert result["locally_identifiable"] is True
    assert result["jacobian_rank"] == 5
    assert result["maximum_log_residual"] < 1e-8


def test_missing_symplectic_observation_is_underdetermined():
    result = infer_parameters(_candidates()["missing_symplectic_scale"])
    assert result["locally_identifiable"] is False
    assert result["jacobian_rank"] < result["parameter_count"]


def test_detector_probabilities_are_checked_separately():
    result = infer_parameters(_candidates()["complete_observations"])
    assert result["detector_status"] == "normalized"


def test_invalid_detector_probabilities_are_reported():
    result = infer_parameters(_candidates()["invalid_detector"])
    assert result["detector_status"] == "invalid"
