import json
from pathlib import Path

from theta_psi_hbar_calibration import HBAR_SI, calibrate_candidate


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "калибровка_по_hbar.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_calibration_recovers_required_common_scale():
    result = calibrate_candidate(_candidates()["matching_defect"])
    assert result["calibrated_c_star_SI"] == HBAR_SI / 2.0
    assert result["calibrated_defect_action_SI"] == HBAR_SI


def test_calibration_exposes_mismatch_for_other_action_shape():
    result = calibrate_candidate(_candidates()["other_observable"])
    assert result["calibrated_defect_action_SI"] == HBAR_SI * 3.0 / 2.0
    assert result["calibration_error_for_matching_shape_SI"] is None


def test_status_is_inverse_calibration():
    result = calibrate_candidate(_candidates()["matching_defect"])
    assert result["status"] == "inverse_calibration_not_derivation"
