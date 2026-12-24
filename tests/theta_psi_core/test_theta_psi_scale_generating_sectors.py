import json
from pathlib import Path

from theta_psi_scale_generating_sectors import analyze_scale_sector


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "scale_generating_candidates.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_vacuum_generates_radial_mass():
    result = analyze_scale_sector(_candidates()["stable_candidate"])
    assert result["radial_mass"] == 2.0


def test_defect_generates_finite_size_and_energy():
    result = analyze_scale_sector(_candidates()["stable_candidate"])
    assert result["defect_size"] == 2.0
    assert result["defect_energy"] == 4.0
    assert result["classical_action_candidate_E_times_L"] == 8.0


def test_action_candidate_is_not_called_hbar():
    result = analyze_scale_sector(_candidates()["stable_candidate"])
    assert result["action_scale_status"] == "candidate_not_identified_with_hbar"


def test_unstable_signs_are_rejected():
    try:
        analyze_scale_sector(_candidates()["bad_signs"])
    except ValueError:
        pass
    else:
        raise AssertionError("неустойчивые коэффициенты не были отклонены")
