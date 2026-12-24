import json
from pathlib import Path

from theta_psi_dimension_quantum_conditions import analyze_candidate, analyze_dimensions, analyze_quantum_transition


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "кандидаты_размерность_квантование.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_dimensionful_action_scale_is_detected():
    result = analyze_dimensions(_candidates()["conditional_chain"])
    assert result["dimensionful_action_scale_exists"] is True
    assert result["status"] == "dimensionful_scale_candidate"


def test_scale_free_candidate_is_not_misread_as_hbar_derivation():
    result = analyze_candidate(_candidates()["current_open_chain"])
    assert result["dimensions"]["status"] == "no_dimensionful_scale_closed"
    assert result["hbar_status"] == "hbar_chain_open"


def test_phase_and_probability_routes_are_computed():
    result = analyze_quantum_transition(_candidates()["conditional_chain"])
    assert result["phases"] == [1.0, 2.0]
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-12
    assert result["transition_status"] == "closed"


def test_closed_q0_chain_still_needs_hbar_identification():
    result = analyze_candidate(_candidates()["conditional_chain"])
    assert result["hbar_status"] == "q0_chain_closed_but_hbar_not_identified"


def test_observed_identification_is_separate_status():
    result = analyze_candidate(_candidates()["hypothetical_identified"])
    assert result["hbar_status"] == "hbar_candidate_identified"
