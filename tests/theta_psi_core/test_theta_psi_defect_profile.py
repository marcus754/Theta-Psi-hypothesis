import json
from pathlib import Path

from theta_psi_defect_profile import analyze_candidate


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "профиль_дефекта_кандидаты.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_profile_minimization_returns_finite_energy():
    result = analyze_candidate(_candidates()["stable_profile"])
    assert result["optimization_success"] is True
    assert result["finite_energy"] is True
    assert result["energy"] > 0


def test_profile_has_stability_diagnostic():
    result = analyze_candidate(_candidates()["stable_profile"])
    assert result["fluctuation_spectrum"]["radial_mass_squared"] > 0
    assert "stable_diagonal_test" in result["fluctuation_spectrum"]


def test_collective_pair_is_explicitly_conditional():
    result = analyze_candidate(_candidates()["stable_profile"])
    assert result["reduced_symplectic"]["status"] == "conditional_on_collective_coordinate"
    assert result["quantum_step"]["status"] == "q0_unknown"


def test_known_q0_gives_only_action_ratio_candidate():
    result = analyze_candidate(_candidates()["stable_profile_with_q0"])
    assert result["quantum_step"]["status"] == "candidate"
    assert result["quantum_step"]["action_over_q0"] > 0
