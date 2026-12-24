import json
from pathlib import Path

from theta_psi_end_to_end_reconstruction import integrate_branch


def _branches():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "сквозные_ветви_q0.json")
    return json.loads(path.read_text(encoding="utf-8"))["branches"]


def test_global_clock_branch_reaches_common_q0_candidate():
    result = integrate_branch(_branches()[0])
    assert result["q0_candidate"] is True
    assert result["status"] == "common_q0_candidate_after_full_diagnostic_chain"


def test_regular_branch_reduction_is_complete():
    result = integrate_branch(_branches()[1])
    assert result["q0_candidate"] is True
    assert all(entry["reduction"]["reduced_nondegenerate"] for entry in result["sectors"])


def test_mixed_normalizations_are_detected():
    result = integrate_branch(_branches()[2])
    assert result["q0_candidate"] is False
    assert result["status"] == "different_sector_normalizations"


def test_chain_contains_all_three_layers():
    result = integrate_branch(_branches()[0])
    sector = result["sectors"][0]
    assert "operator_coefficients" in sector
    assert "dirac" in sector
    assert "reduction" in sector

