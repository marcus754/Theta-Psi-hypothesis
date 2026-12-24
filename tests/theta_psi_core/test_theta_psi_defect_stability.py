import json
from pathlib import Path

from theta_psi_defect_stability import analyze_defect


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "дефектные_кандидаты.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_stable_defect_has_positive_curvature_and_fluctuations():
    result = analyze_defect(_candidates()["stable_defect"])
    assert result["stable"] is True
    assert result["energy_curvature_at_minimum"] > 0
    assert min(result["fluctuation_eigenvalues"]) > 0


def test_classical_action_candidate_is_computed():
    result = analyze_defect(_candidates()["stable_defect"])
    assert result["classical_action_candidate"] == 8.0
    assert result["quantum_status"] == "q0_unknown"


def test_known_q0_can_check_integer_step_without_claiming_derivation():
    result = analyze_defect(_candidates()["stable_defect_with_q0"])
    assert result["action_over_q0"] == 4.0
    assert result["quantum_status"] == "integer_step_candidate"


def test_bad_signs_are_rejected():
    result = analyze_defect(_candidates()["unstable_signs"])
    assert result["stable"] is False
    assert result["status"] == "rejected_signs"
